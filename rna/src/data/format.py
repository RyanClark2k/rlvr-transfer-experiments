"""Prompt formatting: RNAStructure -> text prompt for the model.

See experiment.md §"Input Format".
"""

from __future__ import annotations

from src.data.structure_gen import RNAStructure


PROMPT_TEMPLATE = """\
Given the following RNA secondary structure in dot-bracket notation:

{dot_bracket}

Design an RNA sequence (using A, U, G, C) that folds into this exact structure.
Rules:
- Paired positions (matching parentheses) must form valid Watson-Crick or wobble base pairs: A-U, G-C, or G-U
- The sequence must fold into the target structure as its minimum free energy (MFE) structure

Express your answer as: SEQUENCE = <your sequence>
Example: SEQUENCE = GGGAAACCC"""


def format_prompt(structure: RNAStructure) -> str:
    return PROMPT_TEMPLATE.format(dot_bracket=structure.dot_bracket)
