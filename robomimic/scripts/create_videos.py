import os
import cv2
import argparse
import numpy as np

def create_video_from_images(image_paths, output_video_path, frame_rate=30, interpolation_steps=10):
    """
    Creates a smoothly interpolated video from a list of image paths.

    Args:
        image_paths (list): A list of full paths to the image files.
        output_video_path (str): The path to save the output video file.
        frame_rate (int): The desired frame rate for the output video.
        interpolation_steps (int): Number of frames to generate between each original image.
    """
    if not image_paths:
        print(f"Warning: No images found to create video: {output_video_path}")
        return

    # Read the first image to get frame dimensions
    first_image = cv2.imread(image_paths[0])
    if first_image is None:
        print(f"Error: Could not read the first image: {image_paths[0]}")
        return
    height, width, layers = first_image.shape
    frame_size = (width, height)

    # Initialize the VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, frame_rate, frame_size)

    if not out.isOpened():
        print(f"Error: Could not open video writer for path {output_video_path}")
        return

    print(f"Creating video with {interpolation_steps} interpolation steps between frames...")
    
    # --- START OF MODIFIED SECTION: INTERPOLATION ---
    
    # Iterate through all images except the last one
    for i in range(len(image_paths) - 1):
        # Load the start and end images for the transition
        img1 = cv2.imread(image_paths[i])
        img2 = cv2.imread(image_paths[i+1])

        if img1 is None or img2 is None:
            print(f"Warning: Skipping transition due to missing image at {image_paths[i]} or {image_paths[i+1]}")
            continue
        
        # Ensure images are the same size
        if img1.shape != img2.shape:
            print(f"Warning: Skipping transition due to shape mismatch between {image_paths[i]} and {image_paths[i+1]}")
            continue

        # Write the starting keyframe
        out.write(img1)
        print(f"  - Writing keyframe {i+1}/{len(image_paths)}")

        # Generate and write the interpolated frames
        for step in range(1, interpolation_steps + 1):
            # Calculate the weight for blending
            alpha = step / (interpolation_steps + 1.0)
            
            # Blend img1 and img2
            # The formula is: blended_image = (1 - alpha) * img1 + alpha * img2
            interpolated_frame = cv2.addWeighted(img1, 1 - alpha, img2, alpha, 0)
            out.write(interpolated_frame)

    # Write the very last image to the video to complete the sequence
    last_img = cv2.imread(image_paths[-1])
    if last_img is not None:
        out.write(last_img)
        print(f"  - Writing keyframe {len(image_paths)}/{len(image_paths)}")
        
    # --- END OF MODIFIED SECTION ---

    # Release the VideoWriter and clean up
    out.release()
    print(f"\nSuccessfully saved interpolated video to {output_video_path}")


def main():
    """
    Main function to find, sort, and process images into two videos.
    """
    # Set up the command-line argument parser
    parser = argparse.ArgumentParser(description="Create two smoothly interpolated videos from a folder of alternating camera images.")
    parser.add_argument("folder_path", type=str, help="Path to the folder containing the images.")
    # --- NEW ARGUMENTS ---
    parser.add_argument("--fps", type=int, default=30, help="Frame rate for the output video. Default is 30.")
    parser.add_argument("--steps", type=int, default=10, help="Number of frames to interpolate between each image. More steps = smoother. Default is 10.")
    args = parser.parse_args()

    folder_path = args.folder_path

    # --- 1. Find and sort all image files ---
    try:
        all_files = [f for f in os.listdir(folder_path) if f.lower().endswith('.png')]
    except FileNotFoundError:
        print(f"Error: The folder '{folder_path}' was not found.")
        return
        
    if not all_files:
        print(f"Error: No .png images found in '{folder_path}'.")
        return

    # Sort files numerically based on the timestamp filename
    all_files.sort(key=lambda f: int(os.path.splitext(f)[0]))

    # --- 2. Separate the files for each camera ---
    cam_a_paths = [os.path.join(folder_path, f) for f in all_files[::2]]
    cam_b_paths = [os.path.join(folder_path, f) for f in all_files[1::2]]

    print(f"Found {len(all_files)} total images.")
    print(f"  - {len(cam_a_paths)} keyframes for Camera A")
    print(f"  - {len(cam_b_paths)} keyframes for Camera B")
    print("-" * 30)

    # --- 3. Create the videos ---
    output_a_path = os.path.join(folder_path, 'camera_A_output_smooth.mp4')
    output_b_path = os.path.join(folder_path, 'camera_B_output_smooth.mp4')
    
    # Call the modified function with the new arguments
    print("Processing Camera A...")
    create_video_from_images(cam_a_paths, output_a_path, frame_rate=args.fps, interpolation_steps=args.steps)
    
    print("-" * 30)

    print("Processing Camera B...")
    create_video_from_images(cam_b_paths, output_b_path, frame_rate=args.fps, interpolation_steps=args.steps)

    print("\nProcessing complete.")

if __name__ == "__main__":
    main()