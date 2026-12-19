"""Discover, verify, download, and catalog permitted external industrial datasets and manuals."""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import get_settings
from backend.app.utils.logger import get_logger

logger = get_logger("indusmind.dataset_discovery")


def _download_file(url: str, dest: Path, expected_prefix: bytes | None = None) -> tuple[bool, str, int]:
    """Download a file via streaming HTTP GET and validate basic integrity."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        if expected_prefix is None:
            return True, "downloaded", dest.stat().st_size
        head = dest.read_bytes()[: len(expected_prefix) + 3].lstrip(b"\xef\xbb\xbf")
        if head.startswith(expected_prefix):
            return True, "downloaded", dest.stat().st_size
    try:
        with requests.get(url, stream=True, timeout=60, allow_redirects=True) as resp:
            resp.raise_for_status()
            with dest.open("wb") as handle:
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        handle.write(chunk)
        size = dest.stat().st_size
        if size == 0:
            dest.unlink(missing_ok=True)
            return False, "failed_empty_file", 0
        if expected_prefix is not None:
            head = dest.read_bytes()[: len(expected_prefix) + 3].lstrip(b"\xef\xbb\xbf")
            if not head.startswith(expected_prefix):
                dest.unlink(missing_ok=True)
                return False, f"failed_invalid_header:{head!r}", 0
        return True, "downloaded", size
    except Exception as exc:
        dest.unlink(missing_ok=True)
        return False, f"failed:{type(exc).__name__}:{exc}", 0


def _detect_uci_license(dataset_url: str) -> str:
    """Check the UCI dataset page for its stated Creative Commons license."""
    try:
        resp = requests.get(dataset_url, timeout=25)
        resp.raise_for_status()
        match = re.search(r"CC BY(?:-NC)?(?:-SA)?\s*\d\.\d", resp.text)
        if match:
            return match.group(0)
    except Exception as exc:
        logger.warning("Could not fetch UCI license from %s: %s", dataset_url, exc)
    return "Verify on UCI dataset page (typically CC BY 4.0)"


def main() -> int:
    settings = get_settings()
    settings.ensure_directories()

    # Check UCI license text live
    uci_601_license = _detect_uci_license(
        "https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset"
    )
    uci_447_license = _detect_uci_license(
        "https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems"
    )

    manuals_dir = settings.external_manuals_dir
    pdm_dir = settings.external_datasets_dir / "predictive_maintenance"
    qa_dir = settings.external_datasets_dir / "evaluation_qa"
    pdm_dir.mkdir(parents=True, exist_ok=True)
    qa_dir.mkdir(parents=True, exist_ok=True)

    # 1. Industrial manuals & technical documents (strictly separated from sensor/QA datasets)
    manuals_entries = [
        {
            "dataset_name": "Improving Motor and Drive System Performance: A Sourcebook for Industry",
            "source": "U.S. Department of Energy (DOE) - Advanced Manufacturing Office",
            "url": "https://www.energy.gov/sites/prod/files/2014/04/f15/amo_motors_sourcebook_web.pdf",
            "description": (
                "Public-domain industrial sourcebook covering electric motor and drive system "
                "basics, operating conditions, motor maintenance, efficiency, and adjustable speed drives."
            ),
            "file_format": "PDF",
            "license": "U.S. Government Public Domain (17 U.S.C. 105)",
            "relevance": "High - electric motor maintenance, operating efficiency, and drive guidance",
            "target_path": manuals_dir / "motors" / "DOE_Motor_and_Drive_System_Sourcebook.pdf",
            "expected_prefix": b"%PDF",
            "download": True,
        },
        {
            "dataset_name": "Improving Pumping System Performance: A Sourcebook for Industry (2nd Edition)",
            "source": "U.S. Department of Energy (DOE) / National Laboratory of the Rockies (NLR OSTI Archive) & Hydraulic Institute",
            "url": "https://www.nlr.gov/docs/fy06osti/37637.pdf",
            "description": (
                "Public-domain industrial sourcebook covering centrifugal pump curves, system "
                "curves, operating conditions, troubleshooting, and pumping efficiency."
            ),
            "file_format": "PDF",
            "license": "U.S. Government Public Domain (17 U.S.C. 105)",
            "relevance": "High - industrial pump operating conditions, curves, and maintenance",
            "target_path": manuals_dir / "pumps" / "DOE_Pumping_System_Performance_Sourcebook.pdf",
            "expected_prefix": b"%PDF",
            "download": False,
            "catalog_status": "cataloged_http_403_on_automated_download",
        },
        {
            "dataset_name": "ABB IEC Low Voltage Motor Manuals Portal",
            "source": "ABB Public Technical Documentation Portal",
            "url": "https://global.abb/topic/abbvm/en/support/manuals",
            "description": "Official ABB portal for IEC low-voltage motor installation, operation, and maintenance manuals.",
            "file_format": "PDF (Manufacturer Portal)",
            "license": "Manufacturer Proprietary (Public Reference Portal - manual review required before redistribution)",
            "relevance": "High - matches existing ABB Low Voltage Motor Manual in data/raw/motors",
            "download": False,
        },
        {
            "dataset_name": "Grundfos Product Center Documentation Portal",
            "source": "Grundfos Public Technical Documentation Portal",
            "url": "https://www.grundfos.com/",
            "description": "Official Grundfos portal hosting CR/CRI/CRN centrifugal pump installation and service manuals.",
            "file_format": "PDF (Manufacturer Portal)",
            "license": "Manufacturer Proprietary (Public Reference Portal - manual review required before redistribution)",
            "relevance": "High - matches existing Grundfos pump manuals in data/raw/pumps",
            "download": False,
        },
        {
            "dataset_name": "Siemens Industry Online Support (SIOS) Portal",
            "source": "Siemens Public Technical Documentation Portal",
            "url": "https://support.industry.siemens.com/",
            "description": "Official Siemens portal for SIMOTICS motors, transformers, switchgear, and automation manuals.",
            "file_format": "PDF (Manufacturer Portal)",
            "license": "Manufacturer Proprietary (Public Reference Portal - manual review required before redistribution)",
            "relevance": "High - matches Siemens SIMOTICS motor manual in data/raw/motors",
            "download": False,
        },
        {
            "dataset_name": "WEG Global Download Center",
            "source": "WEG Public Technical Documentation Portal",
            "url": "https://static.weg.net/medias/downloadcenter/",
            "description": "Official WEG download portal for low- and high-voltage induction motor manuals.",
            "file_format": "PDF (Manufacturer Portal)",
            "license": "Manufacturer Proprietary (Public Reference Portal - manual review required before redistribution)",
            "relevance": "High - matches WEG motor manual in data/raw/motors",
            "download": False,
        },
    ]

    # 2. Predictive maintenance & condition monitoring datasets
    pdm_entries = [
        {
            "dataset_name": "AI4I 2020 Predictive Maintenance Dataset",
            "source": "UCI Machine Learning Repository (ID 601, DOI: 10.24432/C5HS5C)",
            "url": "https://archive.ics.uci.edu/static/public/601/data.csv",
            "description": (
                "10,000-row industrial milling predictive maintenance dataset with air/process "
                "temperatures, rotational speed, torque, tool wear, and 5 failure mode labels (TWF, HDF, PWF, OSF, RNF)."
            ),
            "file_format": "CSV",
            "license": uci_601_license,
            "relevance": "High - industrial equipment failure modes and operating parameter monitoring",
            "target_path": pdm_dir / "ai4i2020_predictive_maintenance.csv",
            "expected_prefix": b"UID,",
            "download": True,
        },
        {
            "dataset_name": "Vibrations Signals of a Ball Bearing Fault During Different Operating Conditions",
            "source": "Zenodo (Record 16842422)",
            "url": "https://zenodo.org/api/records/16842422/files/Machines_Data.csv/content",
            "description": (
                "Labeled ball bearing vibration metrics dataset (v-RMS, a-RMS, a-Peak, Temperature, "
                "Crest Factor) across operational and lubrication/grease states."
            ),
            "file_format": "CSV",
            "license": "CC BY 4.0",
            "relevance": "High - rotating machinery bearing vibration and lubrication fault diagnosis",
            "target_path": pdm_dir / "ball_bearing_vibration_metrics.csv",
            "expected_prefix": None,
            "download": True,
        },
        {
            "dataset_name": "CIRA Centrifugal Pump Dataset (Unit A Sample: A_2024-04-10.csv)",
            "source": "Zenodo (DOI: 10.5281/zenodo.15301820)",
            "url": "https://zenodo.org/api/records/15301820/files/A_2024-04-10.csv/content",
            "description": (
                "Industrial centrifugal pump IIoT sensor dataset from CIRA measuring motor/pump "
                "vibrational velocity, peak acceleration, contact/casing temperatures, and outlet pressure."
            ),
            "file_format": "CSV",
            "license": "CC BY 4.0",
            "relevance": "High - centrifugal pump condition monitoring aligned with pump manuals",
            "target_path": pdm_dir / "cira_centrifugal_pump_A_2024-04-10.csv",
            "expected_prefix": None,
            "download": True,
        },
        {
            "dataset_name": "Condition Monitoring of Hydraulic Systems",
            "source": "UCI Machine Learning Repository (ID 447, DOI: 10.24432/C5CW21)",
            "url": "https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems",
            "description": (
                "Multi-sensor hydraulic test rig dataset (2,205 load cycles) tracking cooler, valve, "
                "internal pump leakage, and accumulator conditions."
            ),
            "file_format": "TXT/ZIP (Multi-sensor time series)",
            "license": uci_447_license,
            "relevance": "High - pump leakage and hydraulic fault diagnosis",
            "download": False,
        },
        {
            "dataset_name": "MetroPT-3 Dataset",
            "source": "UCI Machine Learning Repository (ID 791)",
            "url": "https://archive.ics.uci.edu/dataset/791/metropt+3+dataset",
            "description": "Large-scale 1Hz multivariate time-series dataset (1.5M+ rows) from an Air Production Unit compressor.",
            "file_format": "CSV",
            "license": "CC BY 4.0",
            "relevance": "Medium-High - industrial compressor predictive maintenance (large file; cataloged only)",
            "download": False,
        },
    ]

    # 3. Evaluation / question-answer datasets
    qa_entries = [
        {
            "dataset_name": "nvidia/TechQA-RAG-Eval",
            "source": "Hugging Face Datasets",
            "url": "https://huggingface.co/datasets/nvidia/TechQA-RAG-Eval/resolve/main/train.json",
            "description": (
                "Technical support question-answering evaluation dataset derived from TechQA, "
                "formatted for technical document retrieval and QA evaluation."
            ),
            "file_format": "JSON",
            "license": "Apache-2.0",
            "relevance": "High - technical documentation question-answering evaluation benchmark",
            "target_path": qa_dir / "techqa_rag_eval_train.json",
            "expected_prefix": None,
            "download": True,
        },
        {
            "dataset_name": "PrimeQA/TechQA",
            "source": "Hugging Face Datasets",
            "url": "https://huggingface.co/datasets/PrimeQA/TechQA",
            "description": "Full IBM Technotes and technical support question-answering benchmark.",
            "file_format": "TAR.GZ / JSON",
            "license": "Apache-2.0",
            "relevance": "High - full technical QA corpus (cataloged; subset downloaded via TechQA-RAG-Eval)",
            "download": False,
        },
        {
            "dataset_name": "rubentito/mp-docvqa (Multipage DocVQA)",
            "source": "Hugging Face Datasets",
            "url": "https://huggingface.co/datasets/rubentito/mp-docvqa",
            "description": "Multi-page document visual question answering benchmark sourced from industry documents.",
            "file_format": "Parquet / Images",
            "license": "MIT / Research Benchmark (verify dataset card terms)",
            "relevance": "Medium-High - multi-page industrial document understanding benchmark",
            "download": False,
        },
    ]

    def process_group(entries: list[dict]) -> list[dict]:
        results = []
        for entry in entries:
            record = {
                "dataset_name": entry["dataset_name"],
                "source": entry["source"],
                "url": entry["url"],
                "description": entry["description"],
                "file_format": entry["file_format"],
                "license": entry["license"],
                "relevance": entry["relevance"],
            }
            if entry.get("download"):
                target_path: Path = entry["target_path"]
                ok, status, size = _download_file(
                    entry["url"],
                    target_path,
                    expected_prefix=entry.get("expected_prefix"),
                )
                record["download_status"] = status
                record["local_path"] = str(target_path.relative_to(settings.project_root)) if ok else None
                record["file_size_bytes"] = size
                logger.info(
                    "Dataset %-55s | status=%s | size=%d bytes",
                    entry["dataset_name"][:55],
                    status,
                    size,
                )
            else:
                record["download_status"] = entry.get("catalog_status", "cataloged_not_downloaded")
                record["local_path"] = None
                record["file_size_bytes"] = None
            results.append(record)
        return results

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "categories": {
            "industrial_manuals_and_technical_documents": process_group(manuals_entries),
            "predictive_maintenance_datasets": process_group(pdm_entries),
            "evaluation_qa_datasets": process_group(qa_entries),
        },
    }

    report_path = settings.reports_dir / "dataset_discovery.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved dataset discovery report to %s", report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
