import argparse
import json

from .core.types import Query
from .evaluation.harness import EvaluationHarness
from .evaluation.replications import replicate_table_3, replicate_table_5
from .observability.langfuse_manager import get_langfuse_manager
from .patterns import (
    create_p1_cascade,
    create_p2_budgeted,
    create_p3_probe,
    create_p4_verifier,
    create_p5_reconcile,
    create_p6_s1_conflict_tiered,
    create_p7_nemotron_langgraph,
)
from .system1 import get_system1_client
from .system2 import get_system2_client, get_nemotron_catalog


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Thinking, Fast and Slow, Formalized (v2.0): "
            "LangGraph + Langfuse + NVIDIA Nemotron Multi-Model Suite CLI"
        )
    )
    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # Command: run
    run_parser = subparsers.add_parser("run", help="Run a query through the LangGraph dual-process workflow")
    run_parser.add_argument("--text", type=str, required=True, help="Input text state x")
    run_parser.add_argument("--question", type=str, required=True, help="Question instruction")
    run_parser.add_argument("--options", type=str, required=True, help="Comma-separated option choices")
    run_parser.add_argument(
        "--pattern",
        type=str,
        default="P7",
        choices=["P1", "P2", "P3", "P4", "P5", "P6", "P7"],
        help="Pattern P1-P7 (default: P7 Nemotron LangGraph Suite)",
    )
    run_parser.add_argument(
        "--system1",
        type=str,
        default="nemotron_ensemble",
        choices=["nemotron", "nemotron_ensemble", "ensemble", "jev", "laya"],
        help="System 1 engine",
    )
    run_parser.add_argument(
        "--system2",
        type=str,
        default="nemotron",
        choices=["nemotron", "tiered", "qwen"],
        help="System 2 reasoning engine",
    )
    run_parser.add_argument("--tau", type=float, default=0.88, help="Certified act threshold tau")
    run_parser.add_argument("--thread-id", type=str, default=None, help="LangGraph checkpoint thread_id")
    run_parser.add_argument("--checkpointer", type=str, default="memory", choices=["memory", "sqlite"])
    run_parser.add_argument("--mock", action="store_true", help="Use calibrated mock mode instead of live APIs")

    # Command: graph
    graph_parser = subparsers.add_parser("graph", help="Print compiled LangGraph StateGraph Mermaid topology")
    graph_parser.add_argument("--json", action="store_true", help="Output full JSON topology")

    # Command: traces
    traces_parser = subparsers.add_parser("traces", help="Inspect Langfuse / local telemetry traces")
    traces_parser.add_argument("--limit", type=int, default=10, help="Number of recent traces to display")

    # Command: nemotron-status
    subparsers.add_parser("nemotron-status", help="Inspect installed NVIDIA Nemotron models and NIM endpoints")

    # Command: benchmark-s2
    bench2_parser = subparsers.add_parser("benchmark-s2", help="Benchmark System 2 Optimality")
    bench2_parser.add_argument("--samples", type=int, default=40, help="Number of test samples per task")
    bench2_parser.add_argument("--mock", action="store_true", default=True, help="Use calibrated mock mode")

    # Command: benchmark-s1
    bench_parser = subparsers.add_parser("benchmark-s1", help="Head-to-head System 1 benchmark")
    bench_parser.add_argument("--samples", type=int, default=50, help="Number of test samples per task")
    bench_parser.add_argument("--mock", action="store_true", default=True, help="Use calibrated mock mode")
    bench_parser.add_argument("--output", type=str, default=None, help="Path to write standalone HTML report")

    # Command: evaluate
    eval_parser = subparsers.add_parser("evaluate", help="Run Section 8 Pre-Registered Evaluation Protocol")
    eval_parser.add_argument("--mock", action="store_true", default=True, help="Use mock mode for fast benchmark")
    eval_parser.add_argument("--samples", type=int, default=20, help="Max samples per task split")
    eval_parser.add_argument(
        "--system1",
        type=str,
        default="nemotron",
        choices=["nemotron", "nemotron_ensemble", "jev", "laya", "ensemble"],
        help="System 1 provider to evaluate",
    )
    eval_parser.add_argument(
        "--system2",
        type=str,
        default="nemotron",
        choices=["nemotron", "tiered", "qwen"],
        help="System 2 provider to evaluate",
    )

    # Command: replicate
    rep_parser = subparsers.add_parser("replicate", help="Replicate Table 6 and Table 9 from the paper")
    rep_parser.add_argument("--table", type=str, default="all", choices=["6", "9", "3", "5", "all"])

    # Command: server
    srv_parser = subparsers.add_parser("server", help="Launch interactive Web Dashboard")
    srv_parser.add_argument("--host", type=str, default="127.0.0.1")
    srv_parser.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()

    if args.command == "run":
        options = [opt.strip() for opt in args.options.split(",") if opt.strip()]
        query = Query(
            id="cli_query",
            text=args.text,
            question=args.question,
            options=options,
        )
        system1 = get_system1_client(provider=args.system1, use_mock=args.mock, fallback_to_mock=True)
        system2 = get_system2_client(provider=args.system2, use_mock=args.mock)

        if args.pattern == "P1":
            controller = create_p1_cascade(system1=system1, system2=system2, tau=args.tau)
        elif args.pattern == "P2":
            controller = create_p2_budgeted(system1=system1, system2=system2, tau=args.tau)
        elif args.pattern == "P3":
            controller = create_p3_probe(system1=system1, system2=system2, tau=args.tau)
        elif args.pattern == "P4":
            controller = create_p4_verifier(system1=system1, system2=system2, tau=args.tau)
        elif args.pattern == "P5":
            controller = create_p5_reconcile(system1=system1, system2=system2, tau=args.tau)
        elif args.pattern == "P6":
            controller = create_p6_s1_conflict_tiered(
                system1=system1, system2=system2, tau=args.tau, use_mock=args.mock
            )
        else:
            controller = create_p7_nemotron_langgraph(
                system1=system1,
                system2=system2,
                tau=args.tau,
                use_mock=args.mock,
                checkpointer_type=args.checkpointer,
            )

        result = controller.execute(query, thread_id=args.thread_id)
        s1_name = (result.system1.provider or args.system1).upper()
        print("\n" + "=" * 72)
        print(f"LANGGRAPH DUAL-PROCESS DECISION ({args.pattern} | S1: {s1_name} | S2: {args.system2.upper()})")
        print("=" * 72)
        print(f"Action Released : {result.action}")
        print(f"Decision Band   : {result.band.value}")
        print(f"Execution Mode  : {result.mode}")
        print(f"Model Used      : {result.model_used}")
        print(f"Total Tokens    : {result.tokens_spent}")
        print(f"Latency         : {result.total_latency:.3f} s")
        print(f"LangGraph Path  : {' -> '.join(result.graph_path)}")
        print(f"LangGraph Thread: {result.thread_id}")
        print(f"Langfuse Trace  : {result.trace_id} ({result.trace_url})")
        print("-" * 72)
        print(
            f"System 1 ({s1_name}): Choice = {result.system1.action} "
            f"(Confidence = {result.system1.confidence:.2f}, Model = {result.system1.model})"
        )
        print(f"Distribution    : {result.system1.probabilities}")
        if result.qwen:
            print(
                f"System 2        : Choice = {result.qwen.action} "
                f"(Mode = {result.qwen.mode}, Model = {result.qwen.model})"
            )
            if result.qwen.reasoning_trace:
                print(f"Thinking Trace  : {result.qwen.reasoning_trace[:220]}...")
        if result.conformal_set:
            print(f"Conformal Set   : {result.conformal_set}")
        print("=" * 72 + "\n")

    elif args.command == "graph":
        ctrl = create_p7_nemotron_langgraph(use_mock=True)
        if args.json:
            print(json.dumps(ctrl.get_topology(), indent=2))
        else:
            print(ctrl.get_mermaid())

    elif args.command == "traces":
        lf = get_langfuse_manager()
        print(json.dumps({"status": lf.get_status(), "traces": lf.get_recent_traces(limit=args.limit)}, indent=2))

    elif args.command == "nemotron-status":
        print(json.dumps(get_nemotron_catalog(), indent=2))

    elif args.command == "benchmark-s1":
        from .evaluation.benchmark_s1 import (
            run_system1_benchmark,
            format_benchmark_markdown_table,
            generate_html_report,
        )

        print(f"\nRunning System 1 Head-to-Head Benchmark ({args.samples} samples/task, mock={args.mock})...\n")
        results = run_system1_benchmark(samples_per_task=args.samples, use_mock=args.mock)
        print(format_benchmark_markdown_table(results))
        if args.output:
            out_file = generate_html_report(results, args.output)
            print(f"\n[+] Interactive HTML Benchmark Report written to: {out_file}\n")

    elif args.command == "benchmark-s2":
        from .evaluation.benchmark_s2 import (
            run_system2_optimality_benchmark,
            format_s2_benchmark_table,
        )

        print(f"\nRunning System 2 & Conflict Gating Optimality Benchmark ({args.samples} samples/task)...\n")
        res = run_system2_optimality_benchmark(samples_per_task=args.samples, use_mock=args.mock)
        print(format_s2_benchmark_table(res))

    elif args.command == "evaluate":
        harness = EvaluationHarness(
            use_mock=args.mock,
            system1_provider=args.system1,
            system2_provider=args.system2,
        )
        print(
            f"Running Pre-Registered Evaluation Suite "
            f"(system1={args.system1}, system2={args.system2}, mock={args.mock}, samples={args.samples})..."
        )
        results = harness.run_full_suite(max_samples_per_task=args.samples)

        print("\n" + "=" * 70)
        print("PRE-REGISTERED HYPOTHESES VERIFICATION (Table 11)")
        print("=" * 70)
        for h in results["hypotheses"]:
            status_symbol = "[PASS]" if not h["falsified"] else "[FAIL]"
            print(f"{status_symbol} {h['id']}: {h['description']}")
            print(f"       Metric: {h['metric_value']}")
        print(f"\nLangfuse Evaluation Trace ID: {results.get('langfuse_trace_id')}")
        print("=" * 70 + "\n")

    elif args.command == "replicate":
        if args.table in ["6", "3", "all"]:
            t6 = replicate_table_3()
            print("\n" + "=" * 65)
            print("TABLE 6 REPLICATION: Optimal Budgets Under Five Return Curves")
            print("=" * 65)
            print(f"{'Curve':<15} {'Act c>=':<10} {'Give up c<=':<14} {'Peak B*':<10} {'Min B*>0':<10} {'Kept':<6}")
            print("-" * 65)
            for row in t6:
                print(
                    f"{row['curve']:<15} {row['act_c']:<10.2f} {row['give_up_c']:<14.2f} "
                    f"{row['peak_B']:<10} {row['min_B_pos']:<10} {int(row['kept']*100)}%"
                )
            print("=" * 65)

        if args.table in ["9", "5", "all"]:
            t9 = replicate_table_5(n_samples=10000)
            print("\n" + "=" * 75)
            print("TABLE 9 REPLICATION: Worked Example Under Three Prices of Thought")
            print("=" * 75)
            print(f"{'Policy':<25} {'Act':<8} {'Deliberate':<12} {'Give up':<10} {'Tokens':<8} {'Accuracy':<8}")
            print("-" * 75)
            for row in t9:
                print(
                    f"{row['policy']:<25} {row['act_share']:<8} {row['deliberate_share']:<12} "
                    f"{row['give_up_share']:<10} {row['tokens']:<8} {row['accuracy']:<8.3f}"
                )
            print("=" * 75 + "\n")

    elif args.command == "server":
        import uvicorn
        from .web.server import app

        print(f"Starting Think Fast Slow v2.0 (LangGraph + Langfuse + Nemotron) on http://{args.host}:{args.port}")
        uvicorn.run(app, host=args.host, port=args.port)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
