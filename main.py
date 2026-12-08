import cv2
import argparse
import importlib.util
import os
from frame_reader import load_cap


DEFAULT_PIPELINE = os.path.join(os.path.dirname(__file__), "opencl_pipeline.py")


def parse_args():
    parser = argparse.ArgumentParser(description="OpenCV + OpenCL + MOG")
    parser.add_argument("--source", type=int, default=None, help="Camera index (e.g., '0')")
    parser.add_argument(
        "--path",
        type=str,
        default=None,
        choices=["highway", "office", "pedestrian"],
        help="Path to an image folder (e.g., './data/frames')",
    )
    parser.add_argument(
        "--opencl-path",
        type=str,
        default=DEFAULT_PIPELINE,
        help="Python file defining Pipeline with a process(frame) method",
    )
    parser.add_argument(
        "--kernel",
        default=os.path.join(os.path.dirname(__file__), "gmm_kernel.cl"),
        help="Path to the OpenCL GMM kernel file",
    )
    parser.add_argument(
        "--gmm-k", type=int, default=3,
        help="Gaussians per pixel (maximum for the adaptive kernel)",
    )
    parser.add_argument("--gmm-alpha", type=float, default=0.01, help="GMM learning rate in (0, 1)")
    parser.add_argument(
        "--gmm-complexity-prior", type=float, default=0.05,
        help="Complexity reduction prior for the adaptive GMM",
    )
    parser.add_argument(
        "--fps-limit",
        type=int,
        default=30,
        help="Playback frame rate (useful when reading from a folder)",
    )
    return parser.parse_args()


ESC = ord("\x1b")

proj_dir = os.path.dirname(os.path.abspath(__file__))
DATASET_HIGHWAY = os.path.join(proj_dir, "dataset", "highway", "input", "in%06d.jpg")
DATASET_OFFICE = os.path.join(proj_dir, "dataset", "office", "input", "in%06d.jpg")
DATASET_PEDESTRIAN = os.path.join(proj_dir, "dataset", "pedestrian", "input", "in%06d.jpg")


def main():
    args = parse_args()

    if args.path == "highway":
        args.path = DATASET_HIGHWAY
    elif args.path == "office":
        args.path = DATASET_OFFICE
    elif args.path == "pedestrian":
        args.path = DATASET_PEDESTRIAN

    cap = load_cap(args.source, args.path)

    spec = importlib.util.spec_from_file_location("opencl_pipeline", args.opencl_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if os.path.realpath(args.opencl_path) == os.path.realpath(DEFAULT_PIPELINE):
        pipeline = module.Pipeline(
            kernel_path=args.kernel,
            num_gaussians=args.gmm_k,
            alpha=args.gmm_alpha,
            complexity_prior=args.gmm_complexity_prior,
        )
    else:
        pipeline = module.Pipeline()

    mog_cv2 = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=32, detectShadows=False)

    wait_time = 1000 // args.fps_limit if args.fps_limit > 0 else 1
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Can't receive frame (stream end). Exiting ...")
            break

        opencl_output = pipeline.process(frame)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        reference_frame = cv2.medianBlur(gray, 3)
        fg_mask = mog_cv2.apply(reference_frame)

        cv2.imshow("1. Original Frame", frame)
        cv2.imshow("2. OpenCL Output", opencl_output)
        cv2.imshow("3. OpenCV MOG2 Reference", fg_mask)

        if cv2.waitKey(wait_time) & 0xFF == ESC:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
