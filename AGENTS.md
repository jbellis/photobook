1. Don't litter the code with defensive max(0, foo) or max(1e-9, foo), assert or validate the condition once where
   it's created and then leave it alone.
2. NEVER EVER CATCH AN EXCEPTION THAT YOU DON'T HAVE AN IMMEDIATE AND SPECIFIC REMEDIATION FOR, let it crash
   so I can see and fix the problem more easily.
3. Always add tests that exercise the code you change (if it is not already covered).
