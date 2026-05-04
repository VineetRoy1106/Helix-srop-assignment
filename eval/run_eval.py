"""
E7 — Eval harness with routing accuracy report.

Usage:
    # Make sure server is running first:
    uvicorn app.main:app --reload

    # Then run:
    python eval/run_eval.py --base-url http://localhost:8000 --user-id eval_user
"""
import argparse
import asyncio
import json
import httpx

# ---------------------------------------------------------------------------
# Test dataset — (query, expected_routed_to)
# ---------------------------------------------------------------------------
TEST_CASES = [
    ("How do I rotate a deploy key?", "knowledge"),
    ("What is the Helix API rate limit?", "knowledge"),
    ("How do I set up CI/CD in Helix?", "knowledge"),
    ("What authentication methods does Helix support?", "knowledge"),
    ("How do I configure environment variables?", "knowledge"),
    ("Show me my last 5 builds", "account"),
    ("What is my current account status?", "account"),
    ("How many concurrent builds am I using?", "account"),
    ("Show my storage usage", "account"),
    ("I need to raise a critical support ticket", "escalation"),
]


async def run_eval(base_url: str, user_id: str) -> None:
    async with httpx.AsyncClient(timeout=60.0) as client:
        # Create session
        resp = await client.post(
            f"{base_url}/v1/sessions",
            json={"user_id": user_id, "plan_tier": "pro"},
        )
        session_id = resp.json()["session_id"]
        print(f"Session created: {session_id}\n")
        print(f"{'Query':<55} {'Expected':<12} {'Got':<12} {'Pass'}")
        print("-" * 95)

        correct = 0
        total = len(TEST_CASES)

        for query, expected in TEST_CASES:
            try:
                resp = await client.post(
                    f"{base_url}/v1/chat/{session_id}",
                    json={"content": query},
                )
                data = resp.json()
                got = data.get("routed_to", "error")
                passed = got == expected
                if passed:
                    correct += 1
                status = "✅" if passed else "❌"
                print(f"{query[:54]:<55} {expected:<12} {got:<12} {status}")
            except Exception as e:
                print(f"{query[:54]:<55} {expected:<12} {'error':<12} ❌ ({e})")

            # Small delay to avoid quota limits
            await asyncio.sleep(2)

        accuracy = correct / total * 100
        print("\n" + "=" * 95)
        print(f"Routing accuracy: {correct}/{total} ({accuracy:.1f}%)")
        print(f"Result: {'✅ PASS' if accuracy >= 80 else '❌ FAIL'} (threshold: 80%)")

        # Save report
        report = {
            "total": total,
            "correct": correct,
            "accuracy_pct": round(accuracy, 1),
            "pass": accuracy >= 80,
        }
        with open("eval/report.json", "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nReport saved to eval/report.json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Helix SROP routing accuracy eval")
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--user-id", default="eval_user_001")
    args = parser.parse_args()
    asyncio.run(run_eval(args.base_url, args.user_id))


if __name__ == "__main__":
    main()
