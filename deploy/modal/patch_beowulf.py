"""Minimal hosting patches for TrappyBeowulf 977f4ff (2026-09-16).

Keep the upstream trap formula, depth-five cap, and search configuration.
Changes: modern C declaration, request budget, completed-iteration retention,
and machine-readable search metadata. No tablebases or opening book are used.
"""
from pathlib import Path
import sys


def patch(root):
    def replace(name, old, new):
        path = root / name
        source = path.read_text()
        if source.count(old) != 1:
            raise RuntimeError(f'Unexpected upstream source: {name}: {old!r}')
        source = source.replace(old, new)
        notice = '/* Modified for Quiet Knight hosting, 2026-09-16; see patch_beowulf.py. */\n'
        if not source.startswith(notice):
            source = notice + source
        path.write_text(source)

    replace('board.h', '#define BOARD_H', '#define BOARD_H\nvoid PrintPieceFile(int p, FILE *f);')
    replace('main.c', 'Board Current_Board;', 'int QuietKnightBudgetMs = 0, QuietKnightCompletedDepth = 0, QuietKnightTimeLimited = 0, QuietKnightHalfmoves = -1;\nBoard Current_Board;')
    replace('parser.c', '   /* -- Single commands -- */', '''   /* Hosting-only, validated by the HTTP adapter before reaching stdin. */
  if (!strcmp(first,"QKTIME") && nwrd == 2) {
    QuietKnightBudgetMs = (int)strtol(words[1],NULL,10);
    if (QuietKnightBudgetMs < 1000 || QuietKnightBudgetMs > 10000) QuietKnightBudgetMs = 5000;
    return S_NOP;
  }
  if (!strcmp(first,"QKHALFMOVES") && nwrd == 2) {
    QuietKnightHalfmoves = (int)strtol(words[1],NULL,10);
    if (QuietKnightHalfmoves < 0 || QuietKnightHalfmoves >= 100) QuietKnightHalfmoves = -1;
    return S_NOP;
  }
   /* -- Single commands -- */''')
    replace('computil.c', '  B = Current_Board;\n  for (n=0;n<=fifty;n++) {', '  B = Current_Board;\n  if (QuietKnightHalfmoves >= 0) fifty = QuietKnightHalfmoves;\n  for (n=0;n<=fifty;n++) {')
    replace('computil.c', '  if (XBoard) GetTimeLimit();', '''  if (QuietKnightBudgetMs > 0) {
    Params.MoveTime = QuietKnightBudgetMs / 1000.0f;
    QStore = QStoreAll = TRUE;
  }
  else if (XBoard) GetTimeLimit();''')
    replace('computil.c', '  MaxTime = Params.MoveTime;\n\n   /* Only bother', '  MaxTime = Params.MoveTime;\n  if (QuietKnightBudgetMs > 0) return;\n\n   /* Only bother')
    replace('computil.c', 'if (!Params.Test && diffsec*1.5f > MaxTime) return FALSE;', 'if (!Params.Test && diffsec*1.5f > MaxTime) { QuietKnightTimeLimited = 1; return FALSE; }')
    replace('computil.c', 'if (diffsec >= MaxTime) return TRUE;', 'if (diffsec >= MaxTime) { QuietKnightTimeLimited = 1; return TRUE; }')
    replace('comp.c', '  SetStartTime();', '  QuietKnightCompletedDepth = QuietKnightTimeLimited = 0;\n  SetStartTime();')
    replace('comp.c', 'if (AbortFlag && BestMove == NO_MOVE) score = PreviousScore;', 'if (AbortFlag && (QuietKnightBudgetMs > 0 || BestMove == NO_MOVE)) score = PreviousScore;')
    replace('comp.c', '    BestMoveRet = Previous;', '    if (!AbortFlag) QuietKnightCompletedDepth = GlobalDepth;\n    BestMoveRet = Previous;')
    replace('comp.c', '  if (UCI) {\n    fprintf(stdout,"bestmove ");', '''  if (UCI) {
    if (QuietKnightBudgetMs > 0)
      fprintf(stdout,"qkinfo depth %d traps %d search_ms %d limited %d\\n", QuietKnightCompletedDepth, TrapsFound, TimeTaken * 10, QuietKnightTimeLimited);
    fprintf(stdout,"bestmove ");''')


if __name__ == '__main__':
    patch(Path(sys.argv[1]))
