import csv
import statistics
import time

import physioAgent2
from physioAgent2 import agent


# =====================================================
# Configuration
# =====================================================

INPUT_FILE = "benchmark_inputs.csv"
OUTPUT_CSV = "benchmark_results.csv"
SAVE_INTERVAL = 100

FIELDNAMES = [
    "prompt",
    "first_response_seconds",
    "completion_seconds",
    "therapy_type",
    "funding_type",
    "tool_calls",
    "num_options",
    "closest_service_km",
    "average_distance_km",
    "furthest_service_km",
    "all_distances",
    "providers",
    "error",
]


# =====================================================
# Load Test Prompts
# =====================================================

def load_test_prompts(filename):
    prompts = []

    with open(
        filename,
        "r",
        encoding="utf-8"
    ) as file:
        reader = csv.DictReader(file)

        for row in reader:
            prompt = row.get("prompt", "").strip()

            if prompt:
                prompts.append(prompt)

    return prompts


# =====================================================
# Save Results
# =====================================================

def save_results(rows, filename):
    """
    Save all completed benchmark results to the output CSV.

    The file is rewritten at each checkpoint so it contains one
    header and one row for every completed test.
    """

    with open(
        filename,
        "w",
        newline="",
        encoding="utf-8"
    ) as csvfile:
        writer = csv.DictWriter(
            csvfile,
            fieldnames=FIELDNAMES
        )

        writer.writeheader()
        writer.writerows(rows)

    print()
    print(
        f"Checkpoint saved: {len(rows)} entries "
        f"written to {filename}"
    )


# =====================================================
# Classifiers
# =====================================================

def detect_therapy(prompt):
    prompt_lower = prompt.lower()

    if "physio" in prompt_lower:
        return "physiotherapist"

    if "diet" in prompt_lower:
        return "dietitian"

    if (
        "psych" in prompt_lower
        or "mental" in prompt_lower
        or "therapy" in prompt_lower
    ):
        return "psychotherapist"

    return "unknown"


def detect_funding(prompt):
    prompt_lower = prompt.lower()

    if "ohip" in prompt_lower:
        return "ohip"

    if "private" in prompt_lower:
        return "private"

    return "unknown"


# =====================================================
# Agent Call with Retry
# =====================================================

def run_agent(prompt):
    last_error = None

    for attempt in range(3):
        try:
            return agent.run_sync(
                prompt,
                model_settings={
                    "temperature": 0
                }
            )

        except Exception as error:
            last_error = error

            print(
                f"Attempt {attempt + 1}/3 failed"
            )
            print(error)

            if attempt < 2:
                time.sleep(2)

    raise last_error


# =====================================================
# Main Benchmark
# =====================================================

def main():
    rows = []

    test_prompts = load_test_prompts(
        INPUT_FILE
    )

    total_tests = len(test_prompts)

    print(
        f"Loaded {total_tests} benchmark prompts"
    )

    for entry_number, prompt in enumerate(
        test_prompts,
        start=1
    ):
        print()
        print("=" * 70)
        print(prompt)

        # Reset tool-call timer before each test.
        physioAgent2.TOOL_CALLED_TIME = None

        start = time.perf_counter()

        try:
            # =========================================
            # Single Agent Call
            # =========================================

            result = run_agent(prompt)

            end = time.perf_counter()

            completion_time = end - start

            # =========================================
            # First Response Timing
            # =========================================

            if physioAgent2.TOOL_CALLED_TIME is not None:
                first_response_time = (
                    physioAgent2.TOOL_CALLED_TIME
                    - start
                )
            else:
                first_response_time = completion_time

            options = result.output.options

            distances = [
                option.distance_km
                for option in options
                if option.distance_km is not None
            ]

            closest = (
                min(distances)
                if distances
                else None
            )

            average = (
                round(
                    statistics.mean(distances),
                    2
                )
                if distances
                else None
            )

            furthest = (
                max(distances)
                if distances
                else None
            )

            rows.append({
                "prompt":
                    prompt,

                "first_response_seconds":
                    round(
                        first_response_time,
                        3
                    ),

                "completion_seconds":
                    round(
                        completion_time,
                        3
                    ),

                "therapy_type":
                    detect_therapy(prompt),

                "funding_type":
                    detect_funding(prompt),

                "tool_calls":
                    (
                        1
                        if physioAgent2.TOOL_CALLED_TIME
                        is not None
                        else 0
                    ),

                "num_options":
                    len(options),

                "closest_service_km":
                    closest,

                "average_distance_km":
                    average,

                "furthest_service_km":
                    furthest,

                "all_distances":
                    "|".join(
                        str(distance)
                        for distance in distances
                    ),

                "providers":
                    "|".join(
                        option.name
                        for option in options
                    ),

                "error":
                    ""
            })

            print(
                f"First response: "
                f"{first_response_time:.3f}s"
            )

            print(
                f"Completed: "
                f"{completion_time:.3f}s"
            )

            print(
                f"Options returned: "
                f"{len(options)}"
            )

        except Exception as error:
            end = time.perf_counter()

            rows.append({
                "prompt":
                    prompt,

                "first_response_seconds":
                    "",

                "completion_seconds":
                    round(
                        end - start,
                        3
                    ),

                "therapy_type":
                    detect_therapy(prompt),

                "funding_type":
                    detect_funding(prompt),

                "tool_calls":
                    (
                        1
                        if physioAgent2.TOOL_CALLED_TIME
                        is not None
                        else 0
                    ),

                "num_options":
                    0,

                "closest_service_km":
                    "",

                "average_distance_km":
                    "",

                "furthest_service_km":
                    "",

                "all_distances":
                    "",

                "providers":
                    "",

                "error":
                    str(error)
            })

            print("FAILED")
            print(error)

        # Print progress after the current test results.
        print(
            f"Test {entry_number} of "
            f"{total_tests} complete"
        )

        # Save all results after every 100 tests.
        if entry_number % SAVE_INTERVAL == 0:
            save_results(
                rows,
                OUTPUT_CSV
            )

    # Save any remaining results and ensure the final file
    # contains the complete benchmark.
    save_results(
        rows,
        OUTPUT_CSV
    )

    print()
    print("=" * 70)
    print("Benchmark complete.")
    print(
        f"Results saved to {OUTPUT_CSV}"
    )


if __name__ == "__main__":
    main()