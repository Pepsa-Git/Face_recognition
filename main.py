import argparse

from src.io_utils import VideoLoader


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--video",
                        type=str,
                        required=True,
                        help="path to image"
                        )

    args = parser.parse_args()

    try:
        with VideoLoader(args.video) as loader:
            print("Video captured")
            print(f"Image height: {loader.height}, Image width: {loader.width}, "
                  f"FPS: {loader.fps}, total frames: {loader.n_frames}.\n")

            frame_count = 0
            while True:
                frame = loader.read_frame()
                if frame is None:
                    break

                frame_count += 1

            print(f"Video processed, frame count: {frame_count}")

    except ValueError as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()