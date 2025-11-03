"""
Language Detection Database Processing Module

Processes song titles from MySQL database using all 5 language detection models.
Includes batch processing and performance monitoring.
"""

import time
import os
import mysql.connector
from dotenv import load_dotenv
from language_detection import detect_language_lingua, detect_language_fasttext, detect_language_langdetect, detect_language_langid, detect_language_cld3

# Load database connection parameters from environment file
# This keeps sensitive credentials separate from the source code
load_dotenv()

# Establish database connection using environment variables
# Connection is created once and reused throughout the processing
conn = mysql.connector.connect(
    host=os.getenv('DB_HOST'),
    user=os.getenv('DB_USER'),
    password=os.getenv('DB_PASSWORD'),
    database=os.getenv('DB_NAME'),
    charset=os.getenv('DB_CHARSET'),  # Use utf8mb4 for full Unicode support
    port=int(os.getenv('DB_PORT'))
)
cursor = conn.cursor()

# Performance tracking data structures
# Store individual execution times for each detection method to calculate statistics
detection_times = {
    'Lingua': [],      # Individual execution times for Lingua detector
    'FastText': [],    # Individual execution times for FastText detector
    'langdetect': [],  # Individual execution times for langdetect detector
    'langid': [],      # Individual execution times for langid detector
    'CLD3': []         # Individual execution times for CLD3 detector
}

# Store batch-level mean times to track performance trends over time
batch_mean_times = {
    'Lingua': [],      # Mean times per batch for Lingua detector
    'FastText': [],    # Mean times per batch for FastText detector
    'langdetect': [],  # Mean times per batch for langdetect detector
    'langid': [],      # Mean times per batch for langid detector
    'CLD3': []         # Mean times per batch for CLD3 detector
}

# Processing configuration and counters
batch_size = 1000       # Number of records to process before committing transaction
processed = 0           # Total number of titles processed successfully
batch_counter = 0       # Counter for current batch (resets after each commit)

# Fetch all song titles from the database for processing
print("Fetching titles from the unique_songs table...")
cursor.execute("SELECT id, title FROM unique_songs")
rows = cursor.fetchall()  # Load all results into memory (consider cursor iteration for very large datasets)
total_rows = len(rows)
print(f"Found {total_rows} titles to process")

# Prepared SQL statement for updating language detection results
# Uses parameterized queries to prevent SQL injection attacks
update_sql = """
UPDATE unique_songs
SET 
    lingua_language = %s,
    lingua_language_probability = %s,
    fasttext_language = %s,
    fasttext_language_probability = %s,
    langdetect_language = %s,
    langdetect_language_probability = %s,
    langid_language = %s,
    langid_language_probability = %s,
    cld3_language = %s,
    cld3_language_probability = %s
WHERE id = %s
"""


def process_batch_times(batch_size, start_idx):
    """
    Calculate and store mean execution times for current batch.
    Returns dict of method names to mean times.
    """
    for method in detection_times:
        # Calculate mean time for this batch using slice of execution times
        mean_time = sum(detection_times[method][start_idx:]) / batch_size
        # Store batch mean time for trend analysis
        batch_mean_times[method].append(mean_time)

    # Return the latest batch means for immediate reporting
    return {method: batch_mean_times[method][-1] for method in batch_mean_times}


def print_batch_stats(current_batch_means, batch_type="Batch"):
    """
    Print progress statistics and performance metrics for the current batch.
    
    Displays processing progress as a percentage and shows mean execution times
    for each detection method in the current batch. This provides real-time
    feedback on processing speed and method performance.
    
    Args:
        current_batch_means (dict): Mean execution times for each method in current batch
        batch_type (str): Description of the batch type (e.g., "Batch", "Last batch")
    """
    print(f"Processed {processed}/{total_rows} titles ({processed/total_rows*100:.2f}%)")
    print(f"{batch_type} mean execution times:")
    for method in current_batch_means:
        print(f"  {method}:     {current_batch_means[method]:.6f} seconds")

# Process each title
print("Starting language detection...")
start_time = time.time()

for row_id, title in rows:
    # Skip empty titles
    if not title:
        continue

    # Detect language of the title using all five models
    lingua_lang, lingua_prob, lingua_time = detect_language_lingua(title)
    fasttext_lang, fasttext_prob, fasttext_time = detect_language_fasttext(title)
    langdetect_lang, langdetect_prob, langdetect_time = detect_language_langdetect(title)
    langid_lang, langid_prob, langid_time = detect_language_langid(title)
    cld3_lang, cld3_prob, cld3_time = detect_language_cld3(title)

    # Store execution times
    detection_times['Lingua'].append(lingua_time)
    detection_times['FastText'].append(fasttext_time)
    detection_times['langdetect'].append(langdetect_time)
    detection_times['langid'].append(langid_time)
    detection_times['CLD3'].append(cld3_time)

    # Update the database
    try:
        cursor.execute(update_sql, (
            lingua_lang,
            lingua_prob,
            fasttext_lang,
            fasttext_prob,
            langdetect_lang,
            langdetect_prob,
            langid_lang,
            langid_prob,
            cld3_lang,
            cld3_prob,
            row_id
        ))
        processed += 1
        batch_counter += 1

    except Exception as e:
        print(f"Error updating row {row_id}: {e}")

    # Commit transaction when batch size is reached
    if batch_counter >= batch_size:
        conn.commit()

        # Calculate and store batch mean times, then print stats
        start_idx = len(detection_times['Lingua']) - batch_size
        current_batch_means = process_batch_times(batch_size, start_idx)
        print_batch_stats(current_batch_means)

        batch_counter = 0

# Commit any remaining records in the last batch
if batch_counter:
    conn.commit()

    # Calculate and store batch mean times for the last batch, then print stats
    start_idx = len(detection_times['Lingua']) - batch_counter
    current_batch_means = process_batch_times(batch_counter, start_idx)
    print_batch_stats(current_batch_means, "Last batch")

# Calculate total elapsed time
total_time = time.time() - start_time
print(f"\nTotal processing time: {total_time:.2f} seconds")
print(f"Processed {processed} titles")

# Calculate overall mean execution times
overall_means = {}
for method in detection_times:
    overall_means[method] = sum(detection_times[method]) / len(detection_times[method]) if detection_times[method] else 0

# Print overall results
print("\nOverall mean execution times for language detection methods:")
for method in overall_means:
    print(f"{method}:     {overall_means[method]:.6f} seconds")

# Calculate mean of batch means (to show progression over time)
if batch_mean_times['Lingua']:
    batch_means_avg = {}
    for method in batch_mean_times:
        batch_means_avg[method] = sum(batch_mean_times[method]) / len(batch_mean_times[method])

    print("\nMean of batch means (shows progression over time):")
    for method in batch_means_avg:
        print(f"{method}:     {batch_means_avg[method]:.6f} seconds")

# Determine the fastest method
methods = overall_means

fastest_method = min(methods.items(), key=lambda x: x[1])
print(f"\nThe fastest method is {fastest_method[0]} with a mean execution time of {fastest_method[1]:.6f} seconds.")

cursor.close()
conn.close()
