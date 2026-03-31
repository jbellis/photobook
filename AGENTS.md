# Running the program

```
uv run photobook/collage.py --debug /mnt/d/Pictures/Books/2000-2005/
```

You'll get ascii output that you can inspect to see how the page renders went.

Always run with single groups or small numbers unless directed otherwise since each takes a long time to process.


# Testing

Always run tests:
```
uv run python -m pytest
```

Always test the specific changes just made, and if there is likely to be a larger blast radius, test the entire project.

Do not pause for confirmation, always run the tests using your best judgement of which (targeted or full) is more appropriate.


# Style

1. Don't litter the code with defensive max(0, foo) or max(1e-9, foo), assert or validate the condition once where
   it's created and then leave it alone.
2. NEVER EVER CATCH AN EXCEPTION THAT YOU DON'T HAVE AN IMMEDIATE AND SPECIFIC REMEDIATION FOR, let it crash
   so I can see and fix the problem more easily.
3. Always add tests that exercise the code you change (if it is not already covered).
4. Use multiline commit messages that describe the "why" of the change as implied by our conversation, as well
   as important implementation details
   