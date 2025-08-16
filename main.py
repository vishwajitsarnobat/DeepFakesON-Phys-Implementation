import os
import sys
import argparse
from preprocess import preprocess_video
from predict import run_predictions

def main():
    parser = argparse.ArgumentParser(description='DeepFakesON-Phys Video Analysis')
    parser.add_argument('video_path', help='Path to input video file')
    args = parser.parse_args()
    
    if not os.path.isfile(args.video_path):
        print(f"Error: File not found - {args.video_path}")
        sys.exit(1)
        
    # Create output directory
    video_name = os.path.splitext(os.path.basename(args.video_path))[0]
    output_dir = os.path.join(
        os.path.dirname(args.video_path),
        f"{video_name}_processed"
    )
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        # Step 1: Preprocess video
        print("Preprocessing video...")
        motion_dir, appearance_dir = preprocess_video(args.video_path, output_dir)
        
        # Step 2: Run predictions
        print("Running predictions...")
        video_score = run_predictions(motion_dir, appearance_dir)
        
        print(f"\nAnalysis complete! Video score: {video_score:.4f}")
        print(f"Results saved in: {output_dir}")
        
    except Exception as e:
        print(f"Error during processing: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()