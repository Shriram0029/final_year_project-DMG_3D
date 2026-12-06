"""
Efficient SA-FARI subset downloader.

This script:
1. Downloads only the small annotation JSON from Hugging Face.
2. Counts videos per species.
3. Selects the top N species with enough videos.
4. Downloads raw videos from the public GCS bucket.
5. Skips JPEGImages_6fps because the pipeline extracts frames itself.
6. Saves videos into data/raw/<Species>/.

SA-FARI raw videos are stored as extensionless GCS objects, for example:

    sa_fari/sa_fari_train/videos/sa_fari_003140

IMPORTANT -- CONSISTENT LABEL SPACE ACROSS SPLITS:
    SA-FARI's train and test splits have DIFFERENT species distributions.
    Selecting "top N by video count" independently per split produces
    mismatched label spaces -- test species the model never saw during
    training, which it cannot possibly classify correctly.

    To prevent this, the train run WRITES its selected species list to
    selected_species.json, and the test run READS that file by default and
    downloads only those same species. Always run --split train FIRST.

Usage:

    # 1) Train first -- this defines the label space
    python scripts/setup_safari_subset.py --split train \
        --top_n_species 12 \
        --min_videos_per_class 15 \
        --max_videos_per_class 40

    # 2) Test second -- automatically reuses the train species list
    python scripts/setup_safari_subset.py --split test \
        --max_videos_per_class 10

    # (optional) override the species list explicitly
    python scripts/setup_safari_subset.py --split test \
        --species "Pecari tajacu,Nasua narica,Leopardus pardalis"
"""

import os
import json
import argparse
import random
from collections import defaultdict


GCS_BUCKET = "cxl-public-camera-trap"
HF_REPO = "facebook/SA-FARI"

# Written by the train run, read by the test run so both use the same classes.
SPECIES_LIST_FILE = "data/safari_annotations/selected_species.json"


def _sanitize_folder_name(name):
    """Make a safe folder name for Windows and other platforms."""
    invalid = '<>:"/\\|?*'
    cleaned = "".join(c for c in name if c not in invalid)
    return cleaned.strip().replace(" ", "_")


def download_annotation_json(
    split,
    cache_dir="data/safari_annotations",
):
    """
    Download the annotation JSON from the gated Hugging Face dataset.

    Requires Hugging Face authentication:

        hf auth login
    """
    from huggingface_hub import hf_hub_download

    os.makedirs(cache_dir, exist_ok=True)

    filename = f"annotation/sa_fari_{split}_ext.json"

    print(
        f"Downloading {filename} from {HF_REPO} "
        "(annotations only)..."
    )

    path = hf_hub_download(
        repo_id=HF_REPO,
        repo_type="dataset",
        filename=filename,
        local_dir=cache_dir,
    )

    print(f"  -> saved to {path}")

    return path


def _build_species_to_videos(data):
    """Return {species_name: set(video_name)} for POSITIVE pairs only."""

    # Map category IDs to species names.
    cat_to_species = {}

    for category in data["categories"]:
        raw_name = category.get("Species") or category.get("name")

        if raw_name is None:
            continue

        species = str(raw_name).strip()

        if not species or species.lower() == "nan":
            continue

        cat_to_species[category["id"]] = species

    # Map video IDs to video names.
    video_id_to_name = {
        video["id"]: video["video_name"]
        for video in data["videos"]
    }

    # Collect videos containing each species.
    species_to_videos = defaultdict(set)

    for pair in data["video_np_pairs"]:
        # Ignore negative pairs where no masklets were found.
        if pair.get("num_masklets", 0) <= 0:
            continue

        species = cat_to_species.get(pair["category_id"])

        if species is None:
            continue

        video_name = video_id_to_name.get(pair["video_id"])

        if video_name is None:
            continue

        species_to_videos[species].add(video_name)

    return species_to_videos


def select_species_subset(
    annotation_path,
    top_n_species,
    min_videos_per_class,
    max_videos_per_class,
    species_filter=None,
    seed=42,
):
    """
    Parse the annotation JSON and return:

        {
            species_name: [video_name_1, video_name_2, ...]
        }

    If species_filter is given (a list of species names), ONLY those
    species are returned -- top_n_species and min_videos_per_class are
    ignored. This is what keeps the train and test label spaces identical.
    """

    random.seed(seed)

    with open(annotation_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    species_to_videos = _build_species_to_videos(data)

    counts = {
        species: len(video_names)
        for species, video_names in species_to_videos.items()
    }

    print(f"\n{len(counts)} species total in this split's annotations.")

    # ---- Path 1: an explicit species list was supplied (test split) ----
    if species_filter:
        print(
            f"Using a FIXED species list of {len(species_filter)} species "
            "(label space locked to match the train split).\n"
        )

        selected = {}
        missing = []

        for species in species_filter:
            videos = sorted(species_to_videos.get(species, []))

            if not videos:
                missing.append(species)
                print(
                    f"  {species:30s}   0 videos -- NOT PRESENT in this split"
                )
                continue

            available_count = len(videos)

            if len(videos) > max_videos_per_class:
                videos = random.sample(videos, max_videos_per_class)

            selected[species] = videos

            print(
                f"  {species:30s} "
                f"{len(videos):3d} videos "
                f"(of {available_count} available)"
            )

        if missing:
            print(
                f"\nNOTE: {len(missing)} species from the train list have no "
                f"videos in this split: {', '.join(missing)}"
            )
            print(
                "      Those classes will simply have no test videos. That is "
                "fine -- it is far better than the reverse (test species the "
                "model was never trained on, which it could never predict)."
            )

    # ---- Path 2: pick the top N by video count (train split) ----
    else:
        eligible = {
            species: count
            for species, count in counts.items()
            if count >= min_videos_per_class
        }

        ranked = sorted(
            eligible.items(),
            key=lambda item: item[1],
            reverse=True,
        )

        print(
            f"{len(eligible)} species have >= "
            f"{min_videos_per_class} videos."
        )
        print(f"Selecting top {top_n_species} species:\n")

        selected = {}

        for species, available_count in ranked[:top_n_species]:
            videos = sorted(species_to_videos[species])

            if len(videos) > max_videos_per_class:
                videos = random.sample(videos, max_videos_per_class)

            selected[species] = videos

            print(
                f"  {species:30s} "
                f"{len(videos):3d} videos "
                f"(of {available_count} available)"
            )

    total_videos = sum(
        len(video_names)
        for video_names in selected.values()
    )

    print(f"\nTotal videos to download: {total_videos}")

    return selected


def save_species_list(selected, path=SPECIES_LIST_FILE):
    """Persist the chosen species so the test run can reuse the same set."""
    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "w", encoding="utf-8") as file:
        json.dump(sorted(selected.keys()), file, indent=2)

    print(f"\nSaved species list ({len(selected)} species) to {path}")
    print("The --split test run will reuse this automatically.")


def load_species_list(path=SPECIES_LIST_FILE):
    """Load a previously saved species list, or None if absent."""
    if not os.path.exists(path):
        return None

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def download_videos(
    selected,
    split,
    out_root="data/raw",
):
    """
    Download selected raw videos from the public GCS bucket.

    Important:
    SA-FARI stores raw videos as extensionless objects, for example:

        sa_fari/sa_fari_train/videos/sa_fari_003140

    Therefore, this function checks the extensionless object first.
    Common extensions are also supported as fallbacks.
    """
    from google.cloud import storage
    from google.cloud.storage.retry import DEFAULT_RETRY

    # Use anonymous access because the bucket is public.
    client = storage.Client.create_anonymous_client()
    bucket = client.bucket(GCS_BUCKET)

    gcs_prefix = f"sa_fari/sa_fari_{split}/videos"

    # Extensionless objects are checked first.
    candidate_suffixes = (
        "",
        ".mp4",
        ".mov",
        ".MOV",
        ".MP4",
        ".avi",
        ".AVI",
        ".mkv",
        ".MKV",
    )

    for species, video_names in selected.items():
        species_folder = _sanitize_folder_name(species)
        species_dir = os.path.join(out_root, species_folder)

        os.makedirs(species_dir, exist_ok=True)

        print(f"\nProcessing species: {species}")

        for video_name in video_names:
            found = False

            for suffix in candidate_suffixes:
                blob_name = f"{gcs_prefix}/{video_name}{suffix}"
                blob = bucket.blob(blob_name)

                try:
                    exists = blob.exists(client=client)
                except Exception as error:
                    print(
                        f"  ERROR checking {blob_name}: {error}"
                    )
                    continue

                if not exists:
                    continue

                # Preserve the original object name.
                # For extensionless objects, the downloaded file will also
                # remain extensionless.
                destination_name = f"{video_name}{suffix}"
                destination_path = os.path.join(
                    species_dir,
                    destination_name,
                )

                if os.path.exists(destination_path):
                    print(
                        f"  [skip, exists] {destination_path}"
                    )
                else:
                    print(
                        f"  downloading {blob_name} "
                        f"-> {destination_path}"
                    )

                    blob.download_to_filename(
                        destination_path,
                        retry=DEFAULT_RETRY,
                    )

                found = True
                break

            if not found:
                print(
                    f"  WARNING: no video object found for "
                    f"{video_name} under {gcs_prefix}/"
                )
                print(
                    "           Tried extensionless files and "
                    "common video extensions."
                )


def main():
    parser = argparse.ArgumentParser(
        description="Download a manageable SA-FARI raw-video subset."
    )

    parser.add_argument(
        "--split",
        choices=["train", "test"],
        required=True,
        help="Dataset split to download. Run 'train' FIRST.",
    )

    parser.add_argument(
        "--top_n_species",
        type=int,
        default=12,
        help="Number of species to select (train split only).",
    )

    parser.add_argument(
        "--min_videos_per_class",
        type=int,
        default=15,
        help="Skip species with fewer videos than this (train split only).",
    )

    parser.add_argument(
        "--max_videos_per_class",
        type=int,
        default=40,
        help="Maximum number of videos downloaded per species.",
    )

    parser.add_argument(
        "--out_root",
        default="data/raw",
        help="Output directory for downloaded videos.",
    )

    parser.add_argument(
        "--species",
        default=None,
        help=(
            "Comma-separated species list to force (overrides automatic "
            "selection). Normally unnecessary -- the test split reuses the "
            "train split's saved list automatically."
        ),
    )

    parser.add_argument(
        "--ignore_saved_species",
        action="store_true",
        help=(
            "Do NOT reuse the saved train species list on the test split. "
            "Only use this if you deliberately want mismatched label spaces."
        ),
    )

    args = parser.parse_args()

    # ---- Resolve which species to use ----
    species_filter = None

    if args.species:
        species_filter = [
            s.strip() for s in args.species.split(",") if s.strip()
        ]
        print(
            f"Using species list from --species "
            f"({len(species_filter)} species)."
        )

    elif args.split == "test" and not args.ignore_saved_species:
        species_filter = load_species_list()

        if species_filter:
            print(
                f"Reusing the train split's species list "
                f"({len(species_filter)} species) from {SPECIES_LIST_FILE}."
            )
        else:
            print(
                "WARNING: no saved species list found at "
                f"{SPECIES_LIST_FILE}.\n"
                "         Run --split train FIRST so the train and test "
                "label spaces match.\n"
                "         Falling back to independent top-N selection, which "
                "WILL likely produce test\n"
                "         species the model was never trained on."
            )

    annotation_path = download_annotation_json(args.split)

    selected = select_species_subset(
        annotation_path=annotation_path,
        top_n_species=args.top_n_species,
        min_videos_per_class=args.min_videos_per_class,
        max_videos_per_class=args.max_videos_per_class,
        species_filter=species_filter,
    )

    # The train run defines the label space for everything downstream.
    if args.split == "train" and not species_filter:
        save_species_list(selected)

    download_videos(
        selected=selected,
        split=args.split,
        out_root=args.out_root,
    )

    print("\nDone.")
    print("Raw videos were saved under:")
    print(f"  {args.out_root}")

    print(
        "\nYou can now run your dataset preparation pipeline."
    )


if __name__ == "__main__":
    main()