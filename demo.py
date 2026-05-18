import argparse

from src.demo_utils import run_demo


def main():
    parser = argparse.ArgumentParser(description="Run PlanesNet CNN and Random Forest demo predictions.")
    parser.add_argument("--samples", type=int, default=10, help="Number of random test samples to display.")
    args = parser.parse_args()

    run_demo(sample_count=args.samples)


if __name__ == "__main__":
    main()
