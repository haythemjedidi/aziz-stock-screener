# Graph Report - aziz-stock-screener  (2026-12-12)

## Corpus Check
- 3 files · ~800,461 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 49 nodes · 81 edges · 7 communities (4 shown, 3 thin omitted)
- Extraction: 100% EXTRACTED · 0% INFERRED · 0% AMBIGUOUS
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- get_clients
- scan_market
- main
- Andrew Aziz Stock Selection & Trade Bias Workflow
- math

## God Nodes (most connected - your core abstractions)
1. `scan_market()` - 10 edges
2. `main()` - 6 edges
3. `get_clients()` - 6 edges
4. `main()` - 6 edges
5. `Andrew Aziz Stock Selection & Trade Bias Workflow` - 6 edges
6. `get_clients()` - 5 edges
7. `calculate_daily_metrics()` - 5 edges
8. `get_live_price()` - 4 edges
9. `get_account_equity_and_bp()` - 4 edges
10. `get_tradable_us_symbols()` - 4 edges

## Surprising Connections (you probably didn't know these)
- `main()` --calls--> `argparse`  [EXTRACTED]
  scripts/place_order.py →   _Bridges community 4 → community 0_
- `main()` --calls--> `math`  [EXTRACTED]
  scripts/place_order.py →   _Bridges community 4 → community 6_
- `get_tradable_us_symbols()` --references--> `TradingClient`  [EXTRACTED]
  scripts/scan_gappers.py →   _Bridges community 0 → community 1_
- `scan_market()` --calls--> `calculate_trade_plan()`  [EXTRACTED]
  scripts/scan_gappers.py → scripts/scan_gappers.py  _Bridges community 6 → community 1_

## Import Cycles
- None detected.

## Communities (7 total, 3 thin omitted)

### Community 0 - "get_clients"
Cohesion: 0.24
Nodes (4): fetch_72h_news(), get_account_equity_and_bp(), get_clients(), main()

### Community 1 - "scan_market"
Cohesion: 0.32
Nodes (3): calculate_daily_metrics(), get_tradable_us_symbols(), scan_market()

### Community 4 - "main"
Cohesion: 0.38
Nodes (3): get_clients(), get_live_price(), main()

### Community 5 - "Andrew Aziz Stock Selection & Trade Bias Workflow"
Cohesion: 0.29
Nodes (6): 1. Run the Quantitative, News & Trade Plan Scan, 2. Evaluate the 72-Hour Catalyst Column (Web Search Fallback Only), 3. Apply Opening Range, VWAP, 2% Risk & ATR Sanity Rules, 4. Final Output Format, 5. Paper-Trading Bracket Order Execution (`scripts/place_order.py`), Andrew Aziz Stock Selection & Trade Bias Workflow

## Knowledge Gaps
- **3 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `scan_market()` connect `scan_market` to `get_clients`, `scan_gappers.py`, `math`?**
  _High betweenness centrality (0.090) - this node is a cross-community bridge._
- **Why does `get_clients()` connect `main` to `place_order.py`?**
  _High betweenness centrality (0.062) - this node is a cross-community bridge._
- **Why does `get_clients()` connect `get_clients` to `scan_gappers.py`, `main`?**
  _High betweenness centrality (0.053) - this node is a cross-community bridge._