"""End-to-end build: sources + previous playlist + waiting list -> filter -> merge -> check -> pick -> guard -> write."""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import replace
from pathlib import Path
from typing import Iterable, Sequence

from . import m3u
from .channels import Channel, is_excluded, merge
from .checker import check_urls
from .config import Config
from .epg import enrich, fetch_index
from .groups import classify, classify_name, is_excluded_group
from .health import Health, load_health, pick_url, save_health, update_health
from .retired import load_retired, save_retired, update_retired
from .sources import SourceResult, fetch_sources
from .stubs import mark_shared_stubs

log = logging.getLogger(__name__)


class BuildError(RuntimeError):
    """The build produced something that must not be published."""


UNSORTED_GROUP = "Не сортированные"


def run(config: Config, base_dir: Path, force: bool = False) -> int:
    """Build the playlist; returns the number of channels written."""
    results = asyncio.run(fetch_sources(config.sources))
    if not any(r.entries for r in results):
        raise BuildError("All sources failed, keeping the previous playlist")

    output_path = base_dir / config.output.file
    previous_entries = m3u.parse(output_path.read_text(encoding="utf-8")) if output_path.exists() else []
    carried = select_previous(previous_entries, config)
    retired_path = base_dir / config.retired_file
    waiting = [r for r in load_retired(retired_path) if is_carried(r.entry, config)]
    log.info("  waiting list: %d channels", len(waiting))
    channels = merge(select_entries(results, config) + carried + [r.entry for r in waiting])
    channels = enforce_rules(channels, config)
    log.info("Channels after filtering and merging: %d", len(channels))

    urls = [u for ch in channels for u in ch.urls]
    log.info("Checking %d stream URLs...", len(urls))
    checks = asyncio.run(check_urls(urls, config.check.timeout, config.check.workers))
    checks = mark_shared_stubs(channels, checks, config.check.stub_min_channels)
    log.info(
        "  playable now: %d/%d, stub screens: %d",
        sum(r.ok for r in checks.values()), len(checks), sum(r.stub for r in checks.values()),
    )

    health_path = base_dir / config.health_file
    health = update_health(load_health(health_path), checks, config.check.history_size)
    picked = choose_streams(channels, health, config.check.grace_fails, [g.name for g in config.groups])
    picked = apply_template(picked, config, base_dir)
    final = add_guide_info(picked, config)

    previous = len(previous_entries)
    if not force:
        guard(len(final), previous, config.output.min_channels, config.output.min_ratio)

    output_path.write_text(m3u.render(final, config.epg.urls), encoding="utf-8")
    save_health(health_path, health)
    retired = update_retired(waiting, carried, final, config.check.retire_days)
    save_retired(retired_path, retired)
    log.info("Saved %s: %d channels (previous: %d), waiting list: %d", output_path, len(final), previous, len(retired))
    return len(final)


def select_entries(results: Sequence[SourceResult], config: Config) -> list[m3u.Entry]:
    """Entries of all sources (in config order) mapped onto configured groups."""
    selected: list[m3u.Entry] = []
    for result in results:
        kept = 0
        for entry in result.entries:
            if config.skip_vod_files and m3u.is_vod_file(entry.url):
                continue
            if m3u.is_vod_url(entry.url, config.exclude_url_patterns):
                continue
            if is_excluded(entry.name, config.exclude_channels):
                continue
            group = (
                classify_name(entry.name, config.name_groups)
                or url_group([entry.url], getattr(config, "url_groups", ()))
                or classify(entry.group, config.groups, config.exclude_groups)
            )
            if group is None:
                continue
            selected.append(replace(entry, group=group))
            kept += 1
        log.info("  %s: kept %d/%d entries", result.source.name, kept, len(result.entries))
    return selected


def select_previous(entries: Sequence[m3u.Entry], config: Config) -> list[m3u.Entry]:
    """Channels of the last published playlist, re-checked like any source but with the lowest priority.

    A channel a source has dropped stays while its stream still plays; exclusions, URL filters
    and name-based group rules still apply, so the playlist can be cleaned up through config.json.
    """
    kept: list[m3u.Entry] = []
    for entry in entries:
        if m3u.is_vod_url(entry.url, config.exclude_url_patterns):
            continue
        if not is_carried(entry, config):
            continue
        group = (
            classify_name(entry.name, config.name_groups)
            or url_group([entry.url], getattr(config, "url_groups", ()))
            or entry.group
        )
        kept.append(replace(entry, group=group))
    log.info("  previous playlist: kept %d/%d entries", len(kept), len(entries))
    return kept


def is_carried(entry: m3u.Entry, config: Config) -> bool:
    """An already published entry still fits the current config (group exists, nothing excludes it)."""
    known_group = (
        any(g.name == entry.group for g in config.groups)
        or entry.group == UNSORTED_GROUP
    )
    return (
        known_group
        and not is_excluded(entry.name, config.exclude_channels)
        and not is_excluded_group(entry.group, config.exclude_groups)
    )


def url_group(urls: Sequence[str], url_groups) -> str | None:
    """Group for a channel whose URL matches one of the url_groups rules."""
    for rule in url_groups:
        for url in urls:
            lowered = url.lower()
            if any(token.lower() in lowered for token in rule.match):
                return rule.name
    return None


def enforce_rules(channels: Iterable[Channel], config: Config) -> list[Channel]:
    """Final safety net after merge: whatever path an entry took (source, previous playlist
    or waiting list), every merged channel goes through the same rules — banned URLs and
    excluded names are dropped, the group follows name- then URL-based rules."""
    kept: list[Channel] = []
    for ch in channels:
        if is_excluded(ch.name, config.exclude_channels):
            continue
        urls = tuple(
            u for u in ch.urls
            if not m3u.is_vod_url(u, config.exclude_url_patterns)
            and not (config.skip_vod_files and m3u.is_vod_file(u))
        )
        if not urls:
            continue
        group = (
            classify_name(ch.name, config.name_groups)
            or url_group(urls, getattr(config, "url_groups", ()))
            or ch.group
        )
        kept.append(replace(ch, urls=urls, group=group))
    return kept



def apply_template(entries: Sequence[m3u.Entry], config: Config, base_dir: Path) -> list[m3u.Entry]:
    """Sort channels inside every group by the template from sort_order.json.

    The file maps group names to an ordered list of patterns (the brand lineup):
    channels matching an earlier pattern come first, the rest go to the end of
    their group. For groups listed in "unsorted_from" the channels that match
    no pattern are moved into a dedicated group ("Не сортированные").
    """
    path = base_dir / "sort_order.json"
    spec = None
    try:
        spec = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        log.info("  sort_order.json not found or invalid — template sorting skipped")
    if not spec:
        return list(entries)

    group_patterns: dict[str, Sequence[str]] = spec.get("brands", {})
    unsorted_from = set(spec.get("unsorted_from", ()))
    order_index = {g.name: i for i, g in enumerate(config.groups)}
    order_index.setdefault(UNSORTED_GROUP, len(order_index))

    decorated = []
    for entry in entries:
        group = entry.group
        patterns = tuple(group_patterns.get(group, ()))
        idx = next((i for i, p in enumerate(patterns) if is_excluded(entry.name, (p,))), None)
        if idx is None and unsorted_from and group in unsorted_from:
            group = UNSORTED_GROUP
            idx = len(patterns)
        decorated.append(
            (order_index.get(group, len(order_index)), idx if idx is not None else len(patterns), entry.name.lower(), replace(entry, group=group))
        )
    decorated.sort(key=lambda item: item[:3])
    result = [item[3] for item in decorated]
    moved = sum(1 for item in decorated if item[3].group == UNSORTED_GROUP)
    if moved:
        log.info("  template: %d channels moved to %s", moved, UNSORTED_GROUP)
    return result


def choose_streams(
    channels: Iterable[Channel], health: Health, grace_fails: int, group_order: Sequence[str]
) -> list[m3u.Entry]:
    """One entry per channel and per stream URL: a URL already taken by an earlier channel
    (sources are in priority order) is not reused, the later channel falls back to its other URLs."""
    order = {name: i for i, name in enumerate(group_order)}
    picked = []
    used: set[str] = set()
    for ch in channels:
        url = pick_url(replace(ch, urls=tuple(u for u in ch.urls if u not in used)), health, grace_fails)
        if url is not None:
            used.add(url)
            picked.append(m3u.Entry(name=ch.name, url=url, group=ch.group, logo=ch.logo, tvg_id=ch.tvg_id))
    return sorted(picked, key=lambda e: (order.get(e.group, len(order)), e.name.lower()))


def add_guide_info(entries: Sequence[m3u.Entry], config: Config) -> list[m3u.Entry]:
    """Attach EPG ids and missing logos; a failed guide download only costs the enrichment."""
    if not config.epg.urls:
        return list(entries)
    index = asyncio.run(fetch_index(config.epg.urls))
    enriched = enrich(entries, index, config.epg.aliases, config.epg.skip_groups)
    eligible = [e for e in enriched if e.group not in config.epg.skip_groups]
    log.info(
        "EPG matched %d/%d channels, logos %d/%d",
        sum(e.tvg_id in index for e in eligible), len(eligible),
        sum(bool(e.logo) for e in enriched), len(enriched),
    )
    return enriched


def guard(new_count: int, previous_count: int, min_channels: int, min_ratio: float) -> None:
    if new_count < min_channels:
        raise BuildError(f"Only {new_count} channels (< min_channels={min_channels}), keeping the previous playlist")
    if previous_count and new_count < previous_count * min_ratio:
        raise BuildError(
            f"Channel count dropped {previous_count} -> {new_count} (< {min_ratio:.0%}), keeping the previous playlist"
        )
