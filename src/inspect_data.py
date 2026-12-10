import copy

from src.config import load_config
from src.data.fer2013 import build_datasets


def main():
    config = load_config()

    # Disable caching for inspection only.
    # This prevents incomplete-cache warnings when we inspect
    # only the first batch of each dataset.
    inspection_config = copy.deepcopy(config)
    inspection_config["pipeline"]["cache_mode"] = "off"

    datasets, summary = build_datasets(inspection_config)

    print("\nFER-2013 DATASET SUMMARY")
    print("=" * 55)

    for partition, counts in summary.items():
        print(f"\n{partition.upper()}")

        for emotion, count in counts.items():
            print(f"  {emotion:12s}: {count:6d}")

        print(f"  {'TOTAL':12s}: {sum(counts.values()):6d}")

    print("\nPIPELINE SHAPE CHECK")
    print("=" * 55)

    for name, dataset in datasets.items():
        images, labels = next(iter(dataset))

        print(f"\n{name}")
        print("  Image batch shape:", images.shape)
        print("  Label batch shape:", labels.shape)
        print("  Image dtype:", images.dtype)
        print("  Label dtype:", labels.dtype)

        print(
            "  Pixel range:",
            float(images.numpy().min()),
            "to",
            float(images.numpy().max()),
        )


if __name__ == "__main__":
    main()
