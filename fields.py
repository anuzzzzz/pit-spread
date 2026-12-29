"""The data sheet ("template") the model has to fill in.

Each field has:
  name      key the model must use in its JSON answer
  stmt      which statement it is read from: BS, IS or CF
  tags      the standard us-gaap tags that mean this field
  sign      "any"      -> value can be positive or negative
            "positive" -> a cost or a payment, always given as a positive number
  text      what the model is told about the field (plain words)

The answer key is built only from the company's own tagged numbers in the
same filing. A field is asked only when exactly one value matches (see
build_tasks.py), so no key is ever a guess.
"""

FIELDS = [
    # ---------------- balance sheet (a date) ----------------
    dict(name="cash", stmt="BS", sign="any",
         tags=["CashAndCashEquivalentsAtCarryingValue"],
         text="Cash and cash equivalents (not restricted cash, not investments)."),
    dict(name="accounts_receivable", stmt="BS", sign="any",
         tags=["AccountsReceivableNetCurrent"],
         text="Accounts receivable from customers, net, current part."),
    dict(name="inventory", stmt="BS", sign="any",
         tags=["InventoryNet"],
         text="Total inventory."),
    dict(name="total_current_assets", stmt="BS", sign="any",
         tags=["AssetsCurrent"],
         text="Total current assets."),
    dict(name="ppe_net", stmt="BS", sign="any",
         tags=["PropertyPlantAndEquipmentNet"],
         text="Property, plant and equipment, net of depreciation."),
    dict(name="goodwill", stmt="BS", sign="any",
         tags=["Goodwill"],
         text="Goodwill."),
    dict(name="total_assets", stmt="BS", sign="any",
         tags=["Assets"],
         text="Total assets."),
    dict(name="accounts_payable", stmt="BS", sign="any",
         tags=["AccountsPayableCurrent"],
         text="Accounts payable to suppliers, current part."),
    dict(name="total_current_liabilities", stmt="BS", sign="any",
         tags=["LiabilitiesCurrent"],
         text="Total current liabilities."),
    dict(name="total_liabilities", stmt="BS", sign="any",
         tags=["Liabilities"],
         text="Total liabilities."),
    dict(name="retained_earnings", stmt="BS", sign="any",
         tags=["RetainedEarningsAccumulatedDeficit"],
         text="Retained earnings. Negative if it is an accumulated deficit."),
    dict(name="shareholders_equity", stmt="BS", sign="any",
         tags=["StockholdersEquity"],
         text="Total equity that belongs to the company's own shareholders "
              "(leave out noncontrolling interests). Negative if it is a deficit."),

    # ---------------- income statement (a year) ----------------
    dict(name="revenue", stmt="IS", sign="any",
         tags=["Revenues",
               "RevenueFromContractWithCustomerExcludingAssessedTax",
               "RevenueFromContractWithCustomerIncludingAssessedTax",
               "SalesRevenueNet"],
         text="Total revenue (net sales) for the year."),
    dict(name="cost_of_revenue", stmt="IS", sign="positive",
         tags=["CostOfRevenue", "CostOfGoodsAndServicesSold",
               "CostOfGoodsSold", "CostOfServices"],
         text="Total cost of revenue (cost of sales), as a positive number."),
    dict(name="gross_profit", stmt="IS", sign="any",
         tags=["GrossProfit"],
         text="Gross profit. Negative if it is a gross loss."),
    dict(name="research_and_development", stmt="IS", sign="positive",
         tags=["ResearchAndDevelopmentExpense"],
         text="Research and development expense, as a positive number."),
    dict(name="operating_income", stmt="IS", sign="any",
         tags=["OperatingIncomeLoss"],
         text="Operating income. Negative if it is an operating loss."),
    dict(name="interest_expense", stmt="IS", sign="positive",
         tags=["InterestExpense"],
         text="Interest expense, as a positive number."),
    dict(name="pretax_income", stmt="IS", sign="any",
         tags=["IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
               "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments"],
         text="Income before income taxes. Negative if it is a loss."),
    dict(name="income_tax", stmt="IS", sign="any",
         tags=["IncomeTaxExpenseBenefit"],
         text="Income tax. Positive if it is an expense, negative if it is a benefit."),
    dict(name="net_income", stmt="IS", sign="any",
         tags=["NetIncomeLoss"],
         text="Net income that belongs to the company (after noncontrolling "
              "interests, before preferred dividends). Negative if it is a loss."),
    dict(name="eps_diluted", stmt="IS", sign="any",
         tags=["EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted"],
         text="Diluted earnings per share, in dollars per share. Negative if it is a loss."),

    # ---------------- cash flow statement (a year) ----------------
    dict(name="operating_cash_flow", stmt="CF", sign="any",
         tags=["NetCashProvidedByUsedInOperatingActivities",
               "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
         text="Net cash from operating activities. Negative if cash was used."),
    dict(name="investing_cash_flow", stmt="CF", sign="any",
         tags=["NetCashProvidedByUsedInInvestingActivities",
               "NetCashProvidedByUsedInInvestingActivitiesContinuingOperations"],
         text="Net cash from investing activities. Negative if cash was used."),
    dict(name="financing_cash_flow", stmt="CF", sign="any",
         tags=["NetCashProvidedByUsedInFinancingActivities",
               "NetCashProvidedByUsedInFinancingActivitiesContinuingOperations"],
         text="Net cash from financing activities. Negative if cash was used."),
    dict(name="capital_expenditures", stmt="CF", sign="positive",
         tags=["PaymentsToAcquirePropertyPlantAndEquipment",
               "PaymentsToAcquireProductiveAssets"],
         text="Cash paid to buy property, plant and equipment, as a positive number."),
    dict(name="depreciation_amortization", stmt="CF", sign="positive",
         tags=["DepreciationDepletionAndAmortization", "DepreciationAndAmortization",
               "DepreciationAmortizationAndAccretionNet"],
         text="Depreciation and amortization added back in operating activities, as a positive number."),
    dict(name="stock_compensation", stmt="CF", sign="positive",
         tags=["ShareBasedCompensation"],
         text="Stock-based compensation added back in operating activities, as a positive number."),
    dict(name="share_repurchases", stmt="CF", sign="positive",
         tags=["PaymentsForRepurchaseOfCommonStock"],
         text="Cash paid to buy back the company's own common stock, as a positive number."),
    dict(name="dividends_paid", stmt="CF", sign="positive",
         tags=["PaymentsOfDividends", "PaymentsOfDividendsCommonStock"],
         text="Cash dividends paid, as a positive number."),
]

STATEMENT_NAME = {"BS": "balance sheet", "IS": "income statement", "CF": "cash flow statement"}
FIELD_BY_NAME = {f["name"]: f for f in FIELDS}
