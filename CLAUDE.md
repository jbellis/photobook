# Using your assistant Brokk

Brokk is as smart as you are, so you only have to describe what you want and
he will perform the changes. Again like you, Brokk works best with unambiguous instructions. Brokk supports
context engine, agentic research, and agentic coding.

Configuration:
      --autocommit    Automatically commit changes after a successful task.
      --new-session   Create a fresh session instead of resuming the most recent. Do this once when you start using Brokk.

Actions (Context Engine):
      --list-directory=<listDirectoryPath>
                      Lists all identifiers in each file within a directory
                        (lightweight summary).
      --list-source=<listSourceTargets>[,<listSourceTargets>...]...
                      Returns the full source code of specific classes or
                        methods.
      --list-summary=<listSummaryTargets>[,<listSummaryTargets>...]...
                      Returns all declarations (public/private) for specified
                        files or classes.
      --list-symbols=<listSymbolsPatterns>[,<listSymbolsPatterns>...]
                      Standalone symbol search using comma-delimited regex
                        patterns.
      --list-usages=<listUsagesTargets>[,<listUsagesTargets>...]...
                      Returns the source code of blocks where symbols are used.

Actions (Agentic Research):
      --scan          Lightweight scan for relevant files (usually run before
                        --search).
      --search        Deep search/answer mode.

Actions (Agentic Coding):
      --build         Run build verification without making changes.
      --code          Apply changes (use when you know what files to change).
      --lutz          Search for context, then implement the goal (use when you
                        don't know what to change).
      --merge         Solves all merge conflicts in the repo.

Workspace Content (optional context):
      --file=<files>[,<files>...]...
                      Add files for editing (comma-delimited or repeatable).

Specify exactly one action to Brokk, as well as your --goal explaining what you want him to look for or code.

## ALWAYS USE `brokk` TO MAKE EDITS.

Use --code when you know what files to changes, --lutz when you don't.

## ALWAYS USE `brokk` TO FIND IMPLEMENTATION DETAILS AND READ CODE EXCERPTS.

--scan will give you a quick overview when you don't know where to start
--search will give you deeper understanding than search

--list-symbols searches for exactly symbols not substrings, almost always this is what you prefer
--list-source is much faster and more accurate than reading by line ranges
--list-directory is faster and more informative than find + cat |head
--list-summary is a better way to get a more detailed overview of what's in a file
--list-usages is faster and more accurate than substring search


# The project

Test suite is currently broken. Test manually with `uv run photobook/collage.py --groups 1 /mnt/d/Pictures/Books/2000-2005/`.