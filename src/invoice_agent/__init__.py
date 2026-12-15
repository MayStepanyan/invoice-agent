"""Accounts payable agent: reads vendor invoices, matches them to purchase orders, asks a person when they don't fit.

Layout: domain (what an invoice is), reading (PDF to Invoice), purchasing (POs and matching rules),
memory (vendor hints), agent (the LangGraph workflow), config (data paths), cli.
"""
