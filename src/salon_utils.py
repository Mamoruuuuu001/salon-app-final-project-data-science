"""Shared helpers for the Beauty Salon Cross-Sell & Segmentation project.

All notebooks and the Streamlit app import from here so that every phase
uses exactly the same cleaning rules.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
FIG = ROOT / "outputs" / "figures"

SALE_FILE = "Sale Ticket Detail.anonymized.csv"
RETAIL_FILE = "Retail Product List.csv"
SALON_FILE = "Salon Product List.csv"
SERVICE_FILE = "Service List.csv"

# --------------------------------------------------------------------------
# POS "Type" codes. The export has no legend, so these meanings are our
# documented ASSUMPTIONS, inferred from item names and price patterns.
# --------------------------------------------------------------------------
TYPE_LEGEND = {
    "S": "Service / treatment (kept)",
    "P": "Retail product (kept when paid)",
    "L": "Retail product, alternative code (kept when paid)",
    "G": "Gift / promotional freebie (excluded)",
    "C": "Package, membership or campaign line (excluded from baskets)",
    "CP": "Coupon / voucher deduction (excluded)",
    "T": "Complimentary add-on treatment, always MYR 0 (excluded)",
    "U": "Membership credit usage, negative totals (excluded)",
    "CP(R)": "Coupon reversal / refund (excluded)",
    "SP(R)": "Service package refund / reversal (excluded)",
}
SERVICE_TYPES = {"S"}
RETAIL_TYPES = {"P", "L"}

# Items rung with a retail Type code that are NOT take-home products.
# P00058 "HARMONY FACIAL" is a facial treatment course (always sold with a G line
# "HARMONY FACIAL TREATMENT X5" / "HARMONY FACIAL SET"), so it must not count as retail.
RETAIL_CODED_SERVICES = {"P00058"}
# A paid retail line priced far above its catalogue list price is the product share of a
# fixed-price promo set (e.g. "Skin Tag Removal + Biovegetal Mask" at MYR 811-915 for a
# MYR 218 mask). It was not an independent purchase decision, so it is kept out of baskets.
BUNDLE_PRICE_RATIO = 2.5


def norm_code(s: pd.Series) -> pd.Series:
    """Standardise item codes: strip whitespace (incl. inner spaces) and uppercase."""
    return (
        s.astype("string")
        .str.strip()
        .str.upper()
        .str.replace(r"\s+", "", regex=True)
    )


def _read_pos_csv(name: str) -> pd.DataFrame:
    # Each export starts with a blank line + a title line before the header.
    return pd.read_csv(DATA / name, skiprows=2, encoding="utf-8-sig")


def load_raw_sales() -> pd.DataFrame:
    return _read_pos_csv(SALE_FILE)


def load_catalog() -> pd.DataFrame:
    """Union of the retail, salon (professional) and service lookup tables."""
    r = _read_pos_csv(RETAIL_FILE).assign(Catalog="Retail")
    p = _read_pos_csv(SALON_FILE).assign(Catalog="Salon")
    s = _read_pos_csv(SERVICE_FILE).assign(Catalog="Service")
    cols = ["Code", "Name", "Section", "Category", "Cost (MYR)", "Price (MYR)", "Catalog"]
    cat = pd.concat([r[cols], p[cols], s[cols]], ignore_index=True)
    cat = cat[cat["Code"].notna()].copy()
    cat["code_key"] = norm_code(cat["Code"])
    # Retail list wins when a code appears in more than one table.
    order = {"Retail": 0, "Salon": 1, "Service": 2}
    cat = cat.sort_values("Catalog", key=lambda x: x.map(order))
    return cat.drop_duplicates("code_key").reset_index(drop=True)


# --------------------------------------------------------------------------
# Service grouping. 160+ raw service names contain spelling variants of the
# same treatment ("OXY PICO", "OXY - PICO", "I-Oxypico"...). We collapse them
# into business-level treatment groups and broader categories.
# Order matters: first match wins.
# --------------------------------------------------------------------------
SERVICE_GROUP_RULES = [
    (r"FLEXI|PACKAGE|PKG|GRAND OPENING|VOUCHER|DEPOSIT|TOP UP|PROMO$|PARENTS DAY|MOTHER'S DAY", "Package / Promo Bundle"),
    (r"OXY ?-? ?PICO|I-OXY", "Oxy-Pico Laser"),
    (r"ANTI.?BLUE", "Anti-Blue Light Pico Therapy"),
    (r"PICO", "Picojoie Laser"),
    (r"HIFU", "HIFU Lifting"),
    (r"EXPRESCULPT|EMPULSE|\(EMS\)", "ExpreSculpt / EMS Muscle Toning"),
    (r"SLIMMING ACUP|BODYFIT ACC", "Acupuncture (TCM)"),
    (r"SLIMMING", "Body Slimming Session"),
    (r"GLACIAL|FAT|LIPO|VACUSCULPT|SCULPT|SCULLY|MUMMY|MUSCLE GAIN|BODY SLIMMING\)|WHOLE BODY|TARGETED BODY|SHAPE TREATMENT", "Body Contouring Tech"),
    (r"ACCUP|ACUPUN", "Acupuncture (TCM)"),
    (r"GUA ?SHA|GUASA|BO JIN", "Gua Sha Therapy"),
    (r"CUPPING|TCM|MOXIB|HORMON|MERID|DETOXIFICATION|BLOOD|HONEYMOON|WELLNESS CONSULT", "TCM Wellness Therapy"),
    (r"EYELASH|WHISPY|BROWN|BROW", "Lash & Brow"),
    (r"EYE", "Eye Treatment"),
    (r"CLASSIC WELLNESS", "Classic Wellness Facial"),
    (r"THERAP", "Therapeutic Wellness Facial"),
    (r"VITAMIN HYDRATION", "Vitamin Hydration Facial"),
    (r"OXYGEN|JUBILATION", "Oxygen Skin Fitness Facial"),
    (r"ABSOLUTE FIRMING", "Absolute Firming Facial"),
    (r"FAIR SKIN", "Fair Skin Facial"),
    (r"CLARIFYING|DETOXICATION", "Clarifying / Detox Facial"),
    (r"HARMONIE", "Harmonie de Luxe Facial"),
    (r"H I T|HYDRATION & IMMUNE", "H.I.T Immune Therapy"),
    (r"SKIN LUXE|CAVIAR|ROSE RUTIN", "Skin Luxe Peptide Therapy"),
    (r"POST CARE", "Essential Post-Care Treatment"),
    (r"STRESS AWAY", "Stress Away Facial"),
    (r"FACELIFT|F-LIFT", "Instant Facelift"),
    (r"STEM CELL|STEAM CELL|DOC2SKIN|VITAMIN C DRIP|MEDI AESTHETI|PRE MATTURE", "Stem Cell / Medi-Aesthetic"),
    (r"CO2 LASER|DPL|PDT|SKIN TAG|LASER|UPPER LIP", "Laser & Light Therapy"),
    (r"MASSAGE|SPA|MANICURE|PEDICURE", "Massage & Spa"),
    (r"FACIAL|BIOVEGETAL|SWISS|BACK CIAL|PIGMENTATION|OXY SPRAY", "Other Signature Facial"),
]

SERVICE_CATEGORY = {
    "Classic Wellness Facial": "Classic Facials",
    "Therapeutic Wellness Facial": "Classic Facials",
    "Vitamin Hydration Facial": "Classic Facials",
    "Oxygen Skin Fitness Facial": "Classic Facials",
    "Absolute Firming Facial": "Classic Facials",
    "Fair Skin Facial": "Classic Facials",
    "Clarifying / Detox Facial": "Classic Facials",
    "Harmonie de Luxe Facial": "Classic Facials",
    "Stress Away Facial": "Classic Facials",
    "Other Signature Facial": "Classic Facials",
    "Essential Post-Care Treatment": "Classic Facials",
    "Eye Treatment": "Classic Facials",
    "Oxy-Pico Laser": "Machine & Luxe Therapies",
    "Picojoie Laser": "Machine & Luxe Therapies",
    "Anti-Blue Light Pico Therapy": "Machine & Luxe Therapies",
    "HIFU Lifting": "Machine & Luxe Therapies",
    "H.I.T Immune Therapy": "Machine & Luxe Therapies",
    "Skin Luxe Peptide Therapy": "Machine & Luxe Therapies",
    "Instant Facelift": "Machine & Luxe Therapies",
    "Stem Cell / Medi-Aesthetic": "Machine & Luxe Therapies",
    "Laser & Light Therapy": "Machine & Luxe Therapies",
    "Body Slimming Session": "Body Slimming & Massage",
    "ExpreSculpt / EMS Muscle Toning": "Body Slimming & Massage",
    "Body Contouring Tech": "Body Slimming & Massage",
    "Massage & Spa": "Body Slimming & Massage",
    "Acupuncture (TCM)": "TCM & Holistic",
    "TCM Wellness Therapy": "TCM & Holistic",
    "Gua Sha Therapy": "TCM & Holistic",
    "Lash & Brow": "Other Services",
    "Other Service": "Other Services",
    "Package / Promo Bundle": "Package / Promo Bundle",
}
SERVICE_CATEGORIES = [
    "Classic Facials",
    "Machine & Luxe Therapies",
    "Body Slimming & Massage",
    "TCM & Holistic",
    "Other Services",
]


def service_group(name: str) -> str:
    n = str(name).upper()
    for pat, grp in SERVICE_GROUP_RULES:
        if re.search(pat, n):
            return grp
    return "Other Service"


def clean_product_name(name: str) -> str:
    n = re.sub(r"\s+", " ", str(name)).strip()
    return n.title() if n.isupper() else n


# --------------------------------------------------------------------------
# Phase 1 pipeline
# --------------------------------------------------------------------------
def clean_sales(raw: pd.DataFrame, catalog: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    """Return a tidy line-item table and an audit dict describing each step."""
    audit: dict = {"raw_rows": len(raw)}
    df = raw.copy()

    # 1. Report artefacts: Grand Total row, cash-drawer footer, blank rows.
    #    Real line items always carry an Item Code.
    is_item = df["Item Code"].notna() & df["Date"].notna()
    audit["report_rows_removed"] = int((~is_item).sum())
    df = df[is_item].copy()

    # 2. PII: drop the customer-name column; keep only the anonymised code.
    df = df.drop(columns=["Customer"])
    # Ticket-level summary columns are only filled on the first line of a
    # multi-line ticket (NaN on the rest) - drop them, we use line Totals.
    ticket_cols = [
        "Subtotal (MYR)", "Discount (MYR).1", "Tax (MYR)", "Total (MYR).1",
        "Received (MYR)", "Payment Method", "Unnamed: 24", "Cash (MYR)",
        "Card (MYR)", "Cheque (MYR)", "Installment (MYR)", "Others (MYR)", "FOC (MYR)",
    ]
    audit["multi_line_tickets"] = int(df.groupby("Reference No.").size().gt(1).sum())
    df = df.drop(columns=[c for c in ticket_cols if c in df.columns] + ["#"])

    # 3. Types: dates are DD-MM-YYYY hh:mm AM/PM; money and qty to numeric.
    df["Datetime"] = pd.to_datetime(df["Date"], format="%d-%m-%Y %I:%M %p")
    df["VisitDate"] = df["Datetime"].dt.normalize()
    for c in ["Price (MYR)", "Qty", "Discount (MYR)", "Credit", "Total (MYR)"]:
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", ""), errors="coerce").fillna(0.0)
    df = df.rename(columns={
        "Price (MYR)": "Price", "Discount (MYR)": "Discount", "Total (MYR)": "Total",
        "Reference No.": "RefNo", "Customer Code": "CustomerCode", "Item Code": "ItemCodeRaw",
        "Item Name": "ItemName", "Package Item": "PackageItem",
    })
    df["Type"] = df["Type"].astype(str).str.strip().str.upper()
    for c in ["PackageItem", "Prepaid", "FOC"]:
        df[c] = df[c].astype(str).str.strip().str.title().eq("Yes")
    df["TicketNo"] = df["RefNo"].str.split(":").str[0].str.strip()

    # 4. Key normalisation + join to catalogue metadata.
    df["ItemCode"] = norm_code(df["ItemCodeRaw"])
    audit["codes_changed_by_normalisation"] = int((df["ItemCode"] != df["ItemCodeRaw"]).sum())
    if catalog is None:
        catalog = load_catalog()
    cat = catalog.rename(columns={
        "Name": "CatalogName", "Section": "CatSection", "Category": "CatCategory",
        "Price (MYR)": "ListPrice", "Cost (MYR)": "Cost",
    })[["code_key", "CatalogName", "CatSection", "CatCategory", "ListPrice", "Cost", "Catalog"]]
    df = df.merge(cat, how="left", left_on="ItemCode", right_on="code_key").drop(columns="code_key")
    audit["lines_matched_to_catalog"] = float(df["Catalog"].notna().mean())

    # 5. Line classification (FOC / package / freebie logic).
    gross = df["Price"] * df["Qty"]
    df["GrossValue"] = gross.clip(lower=0)
    is_svc = df["Type"].isin(SERVICE_TYPES) & (df["Qty"] > 0)
    is_ret = df["Type"].isin(RETAIL_TYPES) & (df["Qty"] > 0)
    df["ServiceGroup"] = np.where(is_svc, df["ItemName"].map(service_group), None)
    df["ServiceCategory"] = df["ServiceGroup"].map(SERVICE_CATEGORY)

    def classify(r):
        if r["Type"] in SERVICE_TYPES and r["Qty"] > 0:
            if r["ServiceGroup"] == "Package / Promo Bundle":
                return "bundle_admin"          # generic flexi/promo bundle line, no specific treatment
            if r["Total"] > 0 and r["Prepaid"]:
                return "package_purchase"      # buying a prepaid course of sessions
            if r["Total"] > 0:
                return "paid_service"
            return "package_redemption"        # MYR 0 session: prepaid / FOC = Yes / course usage
        if r["Type"] in RETAIL_TYPES and r["Qty"] > 0:
            if r["ItemCode"] in RETAIL_CODED_SERVICES:
                return "service_package_as_retail"   # treatment course rung as a product
            if r["Total"] <= 0:
                return "free_retail"
            if r["ListPrice"] > 0 and r["Total"] / r["Qty"] > BUNDLE_PRICE_RATIO * r["ListPrice"]:
                return "bundle_priced_retail"        # product share of a fixed-price promo set
            return "paid_retail"
        if r["Type"] == "G":
            return "promo_gift"
        return "admin_other"

    df["LineClass"] = df.apply(classify, axis=1)
    audit["line_class_counts"] = df["LineClass"].value_counts().to_dict()

    df["ProductName"] = np.where(
        df["LineClass"].isin(["paid_retail", "free_retail"]),
        df["ItemName"].map(clean_product_name), None,
    )
    df = df.sort_values(["Datetime", "RefNo"]).reset_index(drop=True)
    audit["clean_rows"] = len(df)
    return df, audit


BASKET_CLASSES = {"paid_service", "package_purchase", "package_redemption", "paid_retail"}
SERVICE_CLASSES = {"paid_service", "package_purchase", "package_redemption"}


def session_id(df: pd.DataFrame) -> pd.Series:
    """Visit key = Customer Code + date. Lines without a valid client code ("(None)", "190") are
    anonymous walk-ins: never merge different walk-ins into one basket, key them by their own ticket."""
    sid = df["CustomerCode"].astype(str) + "|" + df["VisitDate"].dt.strftime("%Y-%m-%d")
    anon = ~valid_code(df["CustomerCode"])
    return sid.where(~anon, "WALKIN-" + df["RefNo"].astype(str) + "|" + df["VisitDate"].dt.strftime("%Y-%m-%d"))


def build_sessions(lines: pd.DataFrame) -> pd.DataFrame:
    """One row per visit session = CustomerCode + calendar date.

    Using the visit (not the ticket) matters: front desks often ring the
    treatment and the take-home product on separate tickets on the same day.
    MYR 0 promotional freebies (gift lines, free retail) and admin lines are
    excluded from baskets so they cannot create fake Service -> Retail rules.
    Package purchases and redemptions of a specific treatment ARE kept: the client physically had the treatment and
    is standing at the counter, so they are a cross-sell opportunity.
    """
    b = lines[lines["LineClass"].isin(BASKET_CLASSES)].copy()
    b["Item"] = np.where(
        b["LineClass"] == "paid_retail", "R: " + b["ProductName"].astype(str), "S: " + b["ServiceGroup"].astype(str)
    )
    b["SessionID"] = session_id(b)
    g = b.groupby("SessionID")
    sess = pd.DataFrame({
        "CustomerCode": g["CustomerCode"].first(),
        "VisitDate": g["VisitDate"].first(),
        "Items": g["Item"].agg(lambda x: sorted(set(x))),
        "n_lines": g.size(),
        "ServiceRevenue": g.apply(lambda x: x.loc[x["LineClass"].isin(["paid_service", "package_purchase"]), "Total"].sum(), include_groups=False),
        "RetailRevenue": g.apply(lambda x: x.loc[x["LineClass"] == "paid_retail", "Total"].sum(), include_groups=False),
        "HasRedemption": g["LineClass"].agg(lambda x: (x == "package_redemption").any()),
        "HasPackagePurchase": g["LineClass"].agg(lambda x: (x == "package_purchase").any()),
        "HasFOC": g["FOC"].any(),
        "Discount": g["Discount"].sum(),
        "GrossPaid": g.apply(lambda x: x.loc[x["Total"] > 0, "GrossValue"].sum(), include_groups=False),
    }).reset_index()
    sess["HasService"] = sess["Items"].map(lambda xs: any(i.startswith("S: ") for i in xs))
    sess["HasRetail"] = sess["Items"].map(lambda xs: any(i.startswith("R: ") for i in xs))
    sess["BasketSize"] = sess["Items"].map(len)
    return sess.sort_values("VisitDate").reset_index(drop=True)


def valid_code(s: pd.Series) -> pd.Series:
    """True for a real anonymised client code such as CS00003."""
    return s.astype(str).str.fullmatch(r"CS\d+")


def split_items(items):
    svc = [i for i in items if i.startswith("S: ")]
    ret = [i for i in items if i.startswith("R: ")]
    return svc, ret


def strip_prefix(x: str) -> str:
    return x[3:] if x[:3] in ("S: ", "R: ") else x
