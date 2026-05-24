#!/usr/bin/env python3
"""A small additive API wrapper for decoding sweeps.

The standard official /query route remains available. This script adds
/query_decoding, which accepts temperature, top_p, and max_new_tokens.
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from flask import jsonify, request
from termcolor import colored


TASK_ROOT = Path(__file__).resolve().parents[1]
ROBOREFER_REPO = Path(os.environ.get("ROBOREFER_REPO", TASK_ROOT / "RoboRefer"))
sys.path.insert(0, str(ROBOREFER_REPO / "API"))
import api as official_api  # noqa: E402


app = official_api.app


@app.route("/query_decoding", methods=["POST"])
def query_decoding():
    data = request.get_json()

    image_urls = data.get("image_url", [])
    depth_urls = data.get("depth_url", [])
    enable_depth = data.get("enable_depth", 0)
    text = data.get("text", "")

    image_files = [official_api.decode_base64_to_file(img_b64, prefix="image") for img_b64 in image_urls]

    depth_files = []
    if enable_depth == 1:
        if len(depth_urls) > 0:
            assert len(depth_urls) == len(image_urls), "Depth URL count must equal image URL count"
            depth_files = [official_api.decode_base64_to_file(dp_b64, prefix="depth") for dp_b64 in depth_urls]
        else:
            for img_f in image_files:
                raw_image = cv2.imread(img_f)
                depth = official_api.depth_anything.infer_image(
                    raw_image,
                    input_size=official_api.depth_input_size,
                    device=official_api.DEVICE,
                )
                depth = (depth - depth.min()) / (depth.max() - depth.min()) * 255.0
                depth = depth.astype(np.uint8)
                depth = np.repeat(depth[..., np.newaxis], 3, axis=-1)
                depth_file = official_api.decode_base64_to_file("", prefix="depth")
                cv2.imwrite(depth_file, depth)
                depth_files.append(depth_file)

    prompt = []
    for img_f in image_files:
        if any(img_f.endswith(ext) for ext in [".jpg", ".jpeg", ".png"]):
            prompt.append(official_api.Image(img_f))
        elif any(img_f.endswith(ext) for ext in [".mp4", ".mkv", ".webm"]):
            prompt.append(official_api.Video(img_f))
        else:
            raise ValueError(f"Unsupported media type: {img_f}")

    if enable_depth == 1 and depth_files:
        for dp_f in depth_files:
            prompt.append(official_api.Depth(dp_f))

    if text:
        prompt.append(text)

    generation_config = copy.deepcopy(official_api.vlm_model.default_generation_config)
    temperature = data.get("temperature", None)
    top_p = data.get("top_p", None)
    max_new_tokens = data.get("max_new_tokens", None)

    if temperature is not None:
        generation_config.temperature = float(temperature)
        generation_config.do_sample = float(temperature) > 0.0
    if top_p is not None:
        generation_config.top_p = float(top_p)
        if float(top_p) < 1.0:
            generation_config.do_sample = True
    if max_new_tokens is not None:
        generation_config.max_new_tokens = int(max_new_tokens)

    answer = official_api.vlm_model.generate_content(prompt, generation_config=generation_config)
    print(colored(answer, "cyan", attrs=["bold"]))

    for img_f in image_files:
        os.remove(img_f)
    for dp_f in depth_files:
        os.remove(dp_f)

    response = jsonify({"result": 1, "answer": answer})
    response.headers.set("Content-Type", "application/json")
    return response


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=25547)
    parser.add_argument("--depth_model_path", type=str, required=True)
    parser.add_argument("--vlm_model_path", type=str, required=True)
    args = parser.parse_args()

    official_api.init_models(args.depth_model_path, args.vlm_model_path)
    app.run(host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    main()
