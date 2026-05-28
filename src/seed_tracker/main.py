import argparse
import cv2
import os

from .capture import OpenCVCapture
from .config import TrackingConfig
from .pipeline import SeedTrackerPipeline
from .seeds import load_seeds

def main():
    parser = argparse.ArgumentParser(description="seed tracker thing")
    parser.add_argument("--seeds", required=True, help="dir with seed pics")
    parser.add_argument("--camera", type=int, default=None)
    parser.add_argument("--video", default=None)
    parser.add_argument("--camera-gst", default=None)
    parser.add_argument("--tracker", default="mosse", choices=["mosse", "kcf", "csrt"])
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--acquisition-scale", type=float, default=0.5)
    parser.add_argument("--max-features", type=int, default=500)
    parser.add_argument("--match-ratio", type=float, default=0.78)
    parser.add_argument("--min-match-count", type=int, default=18)
    parser.add_argument("--min-inliers", type=int, default=12)
    parser.add_argument("--reacquire-interval", type=int, default=8)
    parser.add_argument("--local-search-scale", type=float, default=2.0)
    parser.add_argument("--display", action="store_true")
    parser.add_argument("--save", default=None)
    args = parser.parse_args()

    config = TrackingConfig(
        input_width=args.width,
        input_height=args.height,
        acquisition_scale=args.acquisition_scale,
        max_features=args.max_features,
        match_ratio=args.match_ratio,
        min_match_count=args.min_match_count,
        min_inliers=args.min_inliers,
        reacquire_interval=args.reacquire_interval,
        local_search_scale=args.local_search_scale,
        tracker_name=args.tracker,
        display=args.display,
    )

    seed_orb = cv2.ORB_create(nfeatures=config.max_features, fastThreshold=config.fast_threshold)
    seeds = load_seeds(args.seeds, seed_orb)
    
    cap = OpenCVCapture(
        camera_index=args.camera,
        video_path=args.video,
        camera_gst=args.camera_gst,
        width=config.input_width,
        height=config.input_height,
    )
    
    pipe = SeedTrackerPipeline(seeds, config)
    writer = None

    try:
        while True:
            packet = cap.read()
            if packet is None:
                break

            frame = packet.color
            if config.input_width > 0 and config.input_height > 0:
                frame = cv2.resize(frame, (config.input_width, config.input_height), interpolation=cv2.INTER_AREA)

            res = pipe.process(frame)
            out = pipe.draw_overlay(frame, res)

            if args.save and writer is None:
                h, w = out.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"avc1")
                
                if os.name == "nt":
                    writer = cv2.VideoWriter(args.save, cv2.CAP_MSMF, fourcc, 30.0, (w, h))
                else:
                    writer = cv2.VideoWriter(args.save, cv2.CAP_ANY, fourcc, 30.0, (w, h))
                
                if not writer.isOpened():
                    print("yo h264 isnt working, using mp4v instead")
                    fourcc_mp4v = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(args.save, cv2.CAP_ANY, fourcc_mp4v, 30.0, (w, h))

            if writer is not None and writer.isOpened():
                writer.write(out)

            if config.display:
                cv2.imshow("seed-tracker", out)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
