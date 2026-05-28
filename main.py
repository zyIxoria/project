"""
main.py — CLI entry point.

Usage:
  python main.py preprocess          # Preprocess dataset
  python main.py train               # Train all 3 models
  python main.py train dnn           # Train only DNN
  python main.py train xlmr          # Train only XLM-R
  python main.py train fusion        # Train only Fusion
  python main.py evaluate            # Evaluate all models
  python main.py visualize           # Generate all figures
  python main.py all                 # Full pipeline
"""
import sys, os

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return

    cmd = args[0].lower()

    if cmd == "preprocess":
        from src.preprocessing.preprocess import run_preprocessing
        run_preprocessing()

    elif cmd == "train":
        sub = args[1].lower() if len(args) > 1 else "all"
        if sub in ("all", "dnn"):
            from src.training.train_dnn import train_dnn
            train_dnn()
        if sub in ("all", "xlmr"):
            from src.training.train_xlmr import train_xlmr
            train_xlmr()
        if sub in ("all", "fusion"):
            from src.training.train_fusion import train_fusion
            train_fusion()

    elif cmd == "evaluate":
        from src.evaluation.evaluate import run_evaluation
        run_evaluation()

    elif cmd == "visualize":
        from src.evaluation.visualization import generate_all_figures
        generate_all_figures()

    elif cmd == "all":
        from src.preprocessing.preprocess import run_preprocessing
        from src.training.train_dnn import train_dnn
        from src.training.train_xlmr import train_xlmr
        from src.training.train_fusion import train_fusion
        from src.evaluation.evaluate import run_evaluation
        from src.evaluation.visualization import generate_all_figures

        print("=" * 60)
        print("  FULL PIPELINE")
        print("=" * 60)
        run_preprocessing()
        train_dnn()
        train_xlmr()
        train_fusion()
        run_evaluation()
        generate_all_figures()
        print("\n✅  Full pipeline complete!")

    else:
        print(f"Unknown command: {cmd}")
        print(__doc__)


if __name__ == "__main__":
    main()
