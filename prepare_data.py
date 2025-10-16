import bz2
import csv
import shutil

# Step 1: Decompress the dataset
print("Decompressing dataset...")
with bz2.open("data/train.ft.txt.bz2", "rb") as f_in:
    with open("data/train.ft.txt", "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)
print("Decompression complete ✅")

# Step 2: Convert to CSV
print("Converting to CSV...")
input_file = "data/train.ft.txt"
output_file = "data/train.csv"

with open(input_file, "r", encoding="latin-1") as infile, open(output_file, "w", newline="", encoding="utf-8") as outfile:
    writer = csv.writer(outfile)
    writer.writerow(["review", "label"])
    for line in infile:
        parts = line.strip().split(" ", 1)
        if len(parts) == 2:
            label = 1 if "__label__2" in parts[0] else 0
            review = parts[1]
            writer.writerow([review, label])

print("✅ train.csv created successfully!")
