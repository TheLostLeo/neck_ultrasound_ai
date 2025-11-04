"""Training script stub for thyroid ResNet classifier."""
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args()
    print(f"Would train thyroid ResNet for {args.epochs} epochs (stub).")


if __name__ == "__main__":
    main()
