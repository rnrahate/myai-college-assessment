"""LangGraph node implementations grouped by logical responsibility.

These are real graph nodes (not free-form agents): each node is deterministic code
calling the provider gateway/tools under Python-owned policy, and returning typed
state updates. No node can publish results or authorise itself.
"""
