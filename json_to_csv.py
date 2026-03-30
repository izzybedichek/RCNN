# I used Claude to help me with this because I am very unfamiliar with json
import os
import json
import csv
import glob

input_dir = "Data/All"
output_csv = "annotations.csv"

with open(output_csv, "w", newline="") as f:

    # Writing a .csv file with rows containing "filename", "class", "xmin", "ymin", "xmax", "ymax"
    writer = csv.writer(f)
    writer.writerow(["filename", "class", "xmin", "ymin", "xmax", "ymax"])

    # just looking at annotated json files, not the original .jpgs
    for json_path in glob.glob(os.path.join(input_dir, "*.json")):

        # ^ returns .json files as a list of file paths, which I now open and read
        with open(json_path) as jf:
            data = json.load(jf)

        filename = os.path.basename(data["imagePath"])

        # getting xmin, ymin, xmax, ymax
        for shape in data["shapes"]:
            points = shape["points"]
            xs = [p[0] for p in points]
            ys = [p[1] for p in points]
            writer.writerow([
                filename,
                shape["label"],
                min(xs), min(ys),
                max(xs), max(ys)
            ])
