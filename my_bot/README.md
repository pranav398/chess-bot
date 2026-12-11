# Team name: Abracabracadabra

**Members:** Pranav Bagrecha (26B1043), Shresth Suraiya (26B1067)

## Our approach

Our bot uses a **Negamax search with Alpha-Beta pruning** to explore possible moves and choose the best one.
- We use iterative deepening to progressively increase search depth while keeping track of the best move found so far.
- The evaluation function considers material balance, piece-square tables, pawn structure, mobility, bishop pair, rook activity, and king safety.
- We use quiescence search to avoid evaluating positions in the middle of tactical exchanges.
- To improve search efficiency, we implement move ordering, transposition tables with Zobrist hashing, killer moves, and history heuristics.
- Additional optimizations include Principal Variation Search (PVS), Null Move Pruning, Late Move Reductions (LMR), aspiration windows, and Static Exchange Evaluation (SEE).
- The engine adjusts its search according to the available time and maintains a legal fallback move to ensure it can always return a move within the time limit.
- Special attention is given to Chess960 rules, including castling.

## AI tools used

- **ChatGPT:** Used as a development assistant to understand and explore chess engine algorithms, discuss search optimizations, debug implementation issues, and review parts of the code.
- AI assistance was primarily used for technical guidance and identifying potential improvements. The team made the final implementation decisions and evaluated the bot through local bot-vs-bot testing.