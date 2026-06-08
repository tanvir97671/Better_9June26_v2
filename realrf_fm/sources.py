from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SourceSpec:
    name: str
    url: str
    license: str
    measured: bool
    task: str
    notes: str
    download_urls: tuple[str, ...] = ()
    discovery_urls: tuple[str, ...] = ()


MEASURED_SOURCES: dict[str, SourceSpec] = {
    "migou_mod": SourceSpec(
        name="migou_mod",
        url="https://data.mendeley.com/datasets/fkwr8mzndr/1",
        license="CC BY 4.0",
        measured=True,
        task="modulation",
        notes="Over-the-air I/Q measurements for 11 modulation classes.",
        discovery_urls=(
            "https://data.mendeley.com/datasets/fkwr8mzndr/1",
            "http://elb105.com/migou/",
        ),
    ),
    "deeprfsoc": SourceSpec(
        name="deeprfsoc",
        url="https://pureportal.strath.ac.uk/en/datasets/deeprfsoc-dataset-for-modulation-classification/",
        license="Check publisher record",
        measured=True,
        task="modulation",
        notes="RFSoC-transmitted and recorded I/Q samples for eight modulation classes.",
        discovery_urls=(
            "https://pureportal.strath.ac.uk/en/datasets/deeprfsoc-dataset-for-modulation-classification/",
            "https://github.com/axdy/rfsoc_quant_amc",
        ),
    ),
    "caez": SourceSpec(
        name="caez",
        url="https://iip.ethz.ch/datasets/caez.html",
        license="Check dataset page",
        measured=True,
        task="channel_or_device",
        notes="Real-world 5G NR and Wi-Fi CSI measurements from ETH Zurich.",
        download_urls=(
            "https://iis-people.ee.ethz.ch/~caez/5g/caez_5g_indoor.tar.zstd",
            "https://iis-people.ee.ethz.ch/~caez/5g/caez_5g_outdoor.tar.zstd",
            "https://iis-people.ee.ethz.ch/~caez/5g/caez_5g_dev_class.tar.zstd",
            "https://iis-people.ee.ethz.ch/~caez/wifi/caez-wifi-indoor-Lshape.tar.gz",
        ),
        discovery_urls=(
            "https://iip.ethz.ch/datasets/caez.html",
            "https://iis-people.ee.ethz.ch/~caez/5g/csi_features/",
        ),
    ),
    "aerpaw": SourceSpec(
        name="aerpaw",
        url="https://aerpaw.org/dataset-type/i-q-dataset/",
        license="Check dataset page",
        measured=True,
        task="wireless_environment",
        notes="Measured UAV/RF datasets from the AERPAW platform.",
        discovery_urls=(
            "https://aerpaw.org/dataset-type/i-q-dataset/",
            "https://aerpaw.org/experiments/datasets/",
            "https://aerpaw.org/dataset/uav-based-signal-data-collected-at-varying-altitudes-and-sampling-rates-for-wireless-communication-studies/",
            "https://datadryad.org/dataset/doi:10.5061/dryad.2z34tmpvv?public=true",
            "https://aerpaw.org/dataset/april-2022-lte-i-q-measurements-at-multiple-uav-heights/",
        ),
    ),
    "techrec": SourceSpec(
        name="techrec",
        url="https://www.selectdataset.com/dataset/7fff3774aeaade00bf761667dd2bef7b",
        license="Check dataset page",
        measured=True,
        task="wireless_technology",
        notes="Over-the-air LTE, Wi-Fi, and DVB-T I/Q captures.",
        discovery_urls=("https://www.selectdataset.com/dataset/7fff3774aeaade00bf761667dd2bef7b",),
    ),
    "rf_matid": SourceSpec(
        name="rf_matid",
        url="https://ntumars.github.io/project/RFMatID/",
        license="Check project page",
        measured=True,
        task="material_id",
        notes="Wide-band instrument-measured RF material identification dataset.",
        discovery_urls=("https://ntumars.github.io/project/RFMatID/",),
    ),
}


DISALLOWED_MAIN_SOURCES = {
    "radioml",
    "rml2016",
    "rml2018",
    "rml2022",
    "hisarmod",
    "radchar",
    "deepmimo",
    "raymobtime",
    "raytracing",
    "ray_tracing",
    "simulation",
    "simulated",
    "synthetic",
    "generated",
}


def is_disallowed_source(name: str) -> bool:
    normalized = name.lower().replace("-", "").replace("_", "")
    return any(token.replace("_", "") in normalized for token in DISALLOWED_MAIN_SOURCES)
