import argparse
import os
import random
from faker import Faker
import pandas as pd
import numpy as np

# Synthetic dataset generator for leads.
# Creates 50–100 realistic rows with fields expected by the app.

INDUSTRIES = ["saas", "fintech", "healthcare", "education", "retail", "manufacturing"]
ROLES = ["CTO", "VP Engineering", "Founder", "Product Manager", "IT Manager", "Engineer"]
BUDGET_HINTS = ["Low", "Medium", "High", "Unknown"]

URGENCY_KEYWORDS = ["urgent", "migration", "deadline", "asap", "next month"]
BUDGET_KEYWORDS = ["budget approved", "budget", "funded", "budgeted"]
SCALE_SNIPPETS = ["100+ users", "250+ users", "enterprise", "1,000+ users", "500+ users"]

faker = Faker()


def random_message():
    base = faker.paragraph(nb_sentences=2)
    # Randomly blend in weighted keywords/signals
    parts = [base]
    if random.random() < 0.35:
        parts.append(random.choice(URGENCY_KEYWORDS))
    if random.random() < 0.3:
        parts.append(random.choice(SCALE_SNIPPETS))
    if random.random() < 0.3:
        parts.append(random.choice(BUDGET_KEYWORDS))
    return " ".join(parts)


def generate_rows(n: int):
    data = []
    for _ in range(n):
        company_size = int(np.random.choice([25, 60, 120, 180, 220, 500, 1200], p=[0.15, 0.2, 0.2, 0.15, 0.15, 0.1, 0.05]))
        industry = random.choice(INDUSTRIES)
        budget_hint = random.choices(BUDGET_HINTS, weights=[0.25, 0.35, 0.25, 0.15], k=1)[0]
        row = {
            "Name": faker.name(),
            "Email": faker.email(),
            "Company": faker.company(),
            "Industry": industry,
            "Role": random.choice(ROLES),
            "Company_Size": company_size,
            "Message": random_message(),
            "Budget_Hint": budget_hint,
        }
        data.append(row)
    return data


def main():
    parser = argparse.ArgumentParser(description="Generate a synthetic leads CSV.")
    parser.add_argument("--out", type=str, default="data/leads.csv", help="Output CSV path")
    parser.add_argument("--rows", type=int, default=80, help="Number of rows (50–100 recommended)")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    rows = max(10, args.rows)
    df = pd.DataFrame(generate_rows(rows))
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows to {args.out}")


if __name__ == "__main__":
    main()
