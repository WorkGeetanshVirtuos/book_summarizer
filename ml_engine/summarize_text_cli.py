import argparse
from ml_utilities import summarize_text

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True, help="Text to summarize")
    args = ap.parse_args()

    # Run the summarize_text() function
    summary = summarize_text(args.text)
    print(summary)  

if __name__ == "__main__":
    main()
