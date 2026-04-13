import logging
import re
from typing import Any, Union, Set, Dict, Tuple, Optional
import sqlglot
from sqlglot import exp

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Table-level security column registry
# Only org_id is listed for tables that ACTUALLY have that column.
# Tables without org_id must NOT receive org_id injection.
# ---------------------------------------------------------------------------
TABLE_SECURITY_COLUMNS: Dict[str, list[str]] = {
    "oans": ["deleted"],
    "oan_items": ["deleted"],
    "oan_clearances": ["deleted"],
    "oan_item_clearances": ["deleted"],
    "oan_payments": ["deleted"],          # NO org_id — column does not exist
    "branches": ["deleted"],
    "business_lines": ["deleted"],
    "users": ["org_id", "deleted"],
    "products": ["deleted"],
    "product_categories": ["deleted"],
    "product_models": ["deleted"],
    "companies": ["org_id", "deleted"],   # Only table with org_id
    "dealers": ["deleted"],
    "category_segments": ["deleted"],
    "sub_segments": ["deleted"],
    "financial_years": ["deleted"],
    "payment_statuses": ["deleted"],
    "production_statuses": ["deleted"],
    "billing_statuses": ["deleted"],
}

TABLE_GRAINS = {
    "oans": "header",
    "oan_items": "item",
    "oan_clearances": "clearance",
    "oan_item_clearances": "item_workflow",
    "oan_payments": "payment",
}

# ---------------------------------------------------------------------------
# Boolean-equivalent columns that often suffer from T/F vs 1/0 confusion.
# ---------------------------------------------------------------------------
BOOLEAN_EQUIVALENT_COLUMNS: Set[str] = {
    "deleted", "oan_closed", "oan_locked", "oan_unlocked", "verified", "checked",
    "under_revision", "erp_verified", "ho_verified", "vp_verified", "move_to_approval",
    "is_rejected", "cancelled", "product_verified", "erp_code_verified", "js_upload",
    "bom_upload", "ed_upload", "md_upload", "is_projects", "is_subproject",
    "is_accessory", "engg_clearance", "dox_clearance", "branch_clearance",
    "finance_clearance", "stock_available", "allocated", "stock_update",
    "invoice_cancelled", "is_transit_damage", "is_critical", "is_priority",
    "is_cancel", "is_refused", "is_pickslip", "sent_to_accounts", "balance_verified",
    "is_pbg", "day_book_submited", "day_book_completed", "is_history",
    "is_exp_edit", "mail_sent", "receipt_sent", "is_corp_doc_status",
    "corp_mail_sent", "cheque_pdc", "permanent_caution", "oan_deleted", "show_in_selection", 
    "include_reports", "service_include_reports"
}

# ---------------------------------------------------------------------------
# Strict column whitelist: every known-good column per table.
# Used by validate_column_references() to catch hallucinated fields.
# ---------------------------------------------------------------------------
COLUMN_WHITELIST: Dict[str, Set[str]] = {
    "oans": {
        "id", "created", "created_by", "modified", "modified_by", "user_id", "financial_year_id", "quarter_id", "oan_month_year", "oan_status", "oan_no", "type_of_order", "purchase_order_no", "purchase_order_date", "branch_id", "sub_branch_id", "billing_type", "prospect_comp_id", "billing_company_id", "billing_person_id", "shipping_person_id", "delivery_company_id", "concessional_form_excise", "concessional_form_sales_tax", "oan_sp_amount", "pnf_charges", "pnf_per", "gst_pnf_charges", "ed_rate", "education_cess_rate", "sandh_cess", "sales_tax_rate", "service_tax_rate", "freight_charges", "freight_per", "gst_freight_charges", "igst_tax_value", "cgst_tax_value", "sgst_tax_value", "ugst_tax_value", "tax_id", "tax1", "tax2", "tax3", "tax4", "tax5", "tax6", "tax7", "oan_bill_amount", "dealer_id", "orc_amount", "net_sale_price", "road_permit_declaration_form", "delivery_schedule", "payment_terms", "billing_instructions", "guarantee", "delivery_despatch_instructions", "technical_instructions", "insurance_details", "freight_paid_or_to_pay", "orc_accepted_by", "orc_accepted_date", "proforma_invoice_no", "proforma_invoice_date", "remarks", "vendor_code", "preferred_transporter", "door_or_godown_delivery", "octroi_limits", "store_code", "octroi_paid_by", "order_collected_by", "sector", "segment_id", "sub_segment_id", "prepared_by", "prepared_date", "checked_date", "checked_by", "verified_by", "verified_date", "oan_rev_no", "prs_rev_no", "increment_prs_no", "revised_date", "revised_by", "under_revision", "verified", "deleted", "sent_to_factory", "erp_verified", "schdt1", "schqty1", "schdt2", "schqty2", "schdt3", "schqty3", "inserted", "oan_date", "oan_locked", "oan_locked_datetime", "oan_locked_by", "oan_unlocked_datetime", "oan_unlocked_by", "oan_unlocked", "send_thanks_email", "mail_sent_by", "mail_sent_datetime", "spec_template_id", "is_mtn", "is_gst_oan", "business_line_id", "guarantee_id", "pre_delivery_time", "ld", "br_clear_id", "ins_req_id", "accessories", "test_req_id", "oil_cap_qte", "oil_supplied_by", "oil_amount", "less_orc", "po_req_id", "gst_ack_id", "if_spl_id", "oan_pay_opt_id", "is_po_verified", "po_verified_by", "po_verified_date", "br_clear_prod_id", "po_clearence_give_prod_id", "po_clearence_given_bill_id", "is_po_clearence_prod", "is_po_clearence_bill", "warranty_cost", "freight_cost", "additional_accessories", "existing_customer", "production_deleted", "tender_speification", "drawing_no", "reference_no", "po", "revised_po", "is_stn", "bankletter_send_mail", "tcs_tax_percentage", "tcs_tax_value", "pbg_value", "concession_value", "bankletter_sent_date", "bankletter_sent_by", "bank_changed", "bank_confirmed_by", "revised_payment_terms", "revised_payment_access", "mtn_type_id", "previous_oan_no", "app_type_id", "projected_return_dt", "ho_verified", "ho_verified_by", "ho_verified_date", "is_error", "error_by", "oan_remarks", "error_date", "checked", "oem_brand", "machine_model", "ledger_created", "ledger_created_by", "ledger_created_dt", "payment_clearance_sts_id", "revised_payment_terms_dt", "concessional_tax_for_exemption", "sold_to_customer_id", "inv_submission_type_id", "inv_submit_on", "vp_verified", "vp_verified_by", "vp_verified_date", "ho_verification", "booking_date", "is_ems_project", "project_id", "po_value", "payment_term_remarks", "is_admin_cleared", "payment_category_id", "is_orc_checked", "orc_checked_by", "orc_checked_date", "ledger_remarks", "payment_clr_remarks", "ledger_issue_id", "payt_clr_dt", "payt_clr_by", "ups_site_clearance_mail", "ups_site_clr_mail_sent_by", "ups_site_clr_mail_sent_dt", "is_ups_site_clr_doc", "quote_id", "tax_option", "secondary_customer", "tertiary_customer", "payment_term_id", "payment_option_id", "warranty_option_id", "move_to_approval", "po_payment_terms", "rejection_remarks", "is_rejected", "rejected_by", "rejected_date", "checked_remarks", "ho_verified_remarks", "vp_verified_remarks", "verified_remarks", "bm_guarantee_verified", "is_caution_approval", "rc_id", "vp1_verified", "vp1_verified_by", "vp1_verified_date", "vp1_verified_remarks"
    },
    "oan_items": {
        "id", "item_sl_no", "created", "created_by", "modified", "modified_by", "user_id", "company_id", "oan_id", "ordered_item_id", "hs_st_code_id", "business_line_id", "product_category_id", "product_id", "product_model_id", "erp_code_id", "erp_code_suffix", "erp_code_verified", "erp_code_verified_by", "erp_code_verified_date", "rate", "discount", "quantity", "amount", "discount_amount", "description", "required_delivery_date", "orc_item_selected", "dealer_discount", "branch_id", "deleted", "product_verified", "spare2", "spare4", "spare5", "spare6", "spare7", "prs_status_id", "inserted", "exported", "exported_dt_time", "store_code_id", "cancelled", "erp_product_classification_id", "js_upload", "bom_upload", "ed_upload", "md_upload", "guarantee_id", "is_projects", "sub_project_id", "is_subproject", "sub_project_nickname", "site_id", "site_project_no", "product_group_category_id", "ups_remarks", "is_accessory", "tax_value", "tax_percentage", "tax_type_id", "product_type", "service_product", "payment_term_id", "po_payment_terms"
    },
    "oan_payments": {
        "id", "created", "created_by", "modified", "modified_by", "financial_year_id", "oan_id", "oan_no", "spoan_no", "oan_date", "business_line_id", "sp_company", "comp_branch", "buyer", "verified", "oan_amount", "branch_id", "department_id", "status_billing_id", "order_collected_by", "invoice_no", "invoice_date", "invoice_value", "tds", "collected", "balance", "adj_entry", "voucher_no", "credit_received", "payment_terms", "due_date", "payment_status_id", "remarks", "exp_date", "collection_date", "collection_month", "mode_payment_id", "os_day_category", "adv_credit_recv_dt", "adv_clct_dt", "copy_row", "po_no", "po_date", "delivery_date", "installation_clearance_date", "installation_date", "bill_sent_date", "report_no", "ifm", "deleted", "sp_amount", "sub_branch_id", "deposit_date", "deposit_month", "invoice_type_id", "amc_spm_from", "amc_spm_to", "sent_to_accounts", "insertion_type", "service_payment_terms", "docket_no", "docket_date", "transporter_name_id", "credit_received_month", "spares", "amc_calibration_service_visit", "others", "payment_txn_type_id", "cheque_no", "cheque_date", "bank_name", "balance_verified", "balance_verified_date", "balance_verified_by", "ho_admin_remarks", "gst_percentage", "tax_value", "week_of_year", "vp_remarks", "location", "logistics_split_amount", "orc_payable", "remove", "state_id", "inv_to_br", "sc_to_cust", "hc_to_cust", "inv_delv_dt", "is_caution", "merged_company_id", "due_date_basis_id", "dd_days", "write_off", "write_off_status_id", "write_off_remarks", "completed_date", "invoice_submission_type_id", "is_pbg", "day_book_remarks", "day_book_submited", "day_book_submited_date", "day_book_completed", "is_history", "handling_charges", "is_exp_edit", "pbg_exp_dt", "mail_sent", "mail_sent_by", "mail_sent_date", "pbg_ret_remarks", "scn_no", "pbg_remarks", "pbg_payment_status_id", "pbg_handled_by", "pbg_type_id", "pbg_add", "cost_code", "inward_no", "credit_note", "tds_adj", "delivery_intimation", "delivery_intimation_sent_by", "delivery_intimation_sent_date", "cleared_caution", "branch_payment_sts_id", "bill_submission_reason", "receipt_sent", "receipt_sent_by", "receipt_sent_dt", "receipt_sent_cnt", "escalation_user_id", "delivery_delay_reason_id", "bill_submission_criteria_id", "is_corp_doc_status", "corp_mail_sent", "corp_mail_sent_by", "corp_mail_sent_date", "vp_comments", "bm_comments", "advance_amount", "buy_back_amount", "write_off_amount", "cheque_pdc", "permanent_caution"
    },
    "oan_clearances": {
        "id", "user_id", "created", "created_by", "modified", "modified_by", "company_id", "oan_date", "oan_no", "oan_rev_no", "branch_id", "sub_branch_id", "oan_amount", "oan_sp_amount", "payment_terms_id", "finance_remarks", "dox_remarks", "oan_id", "deleted", "oan_closed", "dox_clearance_status_id", "oan_item_category_id", "oan_locked", "oan_locked_datetime", "oan_locked_by", "oan_unlocked_datetime", "oan_unlocked_by", "oan_unlocked", "unlock_oan", "oan_deleted", "fin_clearance_status_id", "oan_verified_date", "ho_clearance_date", "ho_clearance_days", "prod_unlock", "payment_terms", "order_collected_by", "segment_id", "sub_segment_id", "delivery_company_id", "po_no", "po_date", "guarantee_id", "financial_year_id", "retain_prd_det", "drawing_det", "revised_payment_terms"
    },
    "oan_item_clearances": {
        "id", "user_id", "created", "created_by", "modified", "modified_by", "oan_id", "oan_item_id", "oan_item_product_id", "oan_item_model_id", "oan_item_quantity", "oan_item_amount", "oan_item_drg_rev_no", "deviations", "engg_remarks", "branch_remarks", "engg_clearance", "dox_clearance", "production_status_id", "oan_days", "delay_days", "fg_days", "lead_time", "invoice_no", "invoice_date", "invoice_amount", "transporter_name_id", "freight_basis_id", "docket_no", "docket_date", "logistics_remarks", "packing_condition_remarks", "transit_damage_remarks", "transit_damage_value", "transit_damage_no", "send_email", "copy_row", "production_planning_remarks", "deleted", "parent_oan_item_clerance_id", "po_oan_matched", "root_item", "oan_item_deleted", "oan_closed", "engg_clearance_oan_item", "delivery_type_id", "branch_clearance", "oan_item_category_id", "oan_item_lock", "business_line_id", "delv_reqd_date", "actual_delv_date", "delv_comm_date", "production_plan_date", "production_finished_date", "actual_start_date", "actual_fin_date", "freight_amount", "weight", "oan_item_drg_date", "split_oan_item_quantity", "cod", "engg_clearance_status_id", "branch_clearance_status_id", "billing_status_id", "split_invoice", "logistics_split_quantities", "logistics_split_amount", "logistics_deleted_id", "logistics_split_qty", "logistics_deleted", "oan_item_drg_no", "branch_prioritiy_id", "oan_status_id", "finance_clearance", "packing_type_id", "overall_clearance_status", "erp_code_id", "cabinet", "cabinet_vendor", "cabinet_exp_date", "variac", "variac_vendor", "variac_exp_date", "oan_verified_lead_time", "oan_verified_date", "engg_clearance_date", "engg_clearance_days", "branch_clearance_days", "production_days", "prod_unlock", "dispatch_days", "planned_week", "packing_status", "testing_status", "packing_date", "bbt_it", "production_stages_id", "dispatch_status", "prd_lead_time", "exp_prd_fin_date", "plan_week", "logistics_plan_week", "prd_week_number", "logistics_week_number", "mech_assembly", "line_assembly", "first_level_testing", "fqc", "ca", "packing", "total_time", "material_exp_date", "estimated_delv_date", "freight_percentage", "prd_line_id", "billing_issue", "serial_no", "mail_sent_by", "mail_sent_datetime", "mail_sent_by_after_month", "mail_sent_datetime_after_month", "send_thanks_email_after_month", "mail_sent_by_after_6month", "mail_sent_datetime_after_6month", "send_thanks_email_after_6month", "mail_sent_by_after_11month", "mail_sent_datetime_after_11month", "send_thanks_email_after_11month", "due_date", "bom", "co", "select_row", "rp_no", "wb_received_date", "wb_expiry_date", "days_for_disp_delv", "prd_split_amount", "contract_days", "extra_from_contract_days", "contract_freight_cost", "actual_freight_cost", "difference_freight_amnt", "correct", "swap_operation", "waybill_required", "jj_no", "city_id", "district_id", "state_id", "transporter_mode_id", "length_consignment", "breadth_consignment", "height_consignment", "is_crn", "is_mtn", "unloading_charges", "request_date", "actual_charges_paid", "region", "volume_weight", "not_to_send_mails", "invoice_entered_date", "lr_entered_date", "invoice_modified_date", "lr_modified_date", "despatched_send_mail", "despatched_mail_time_date", "ho_status_id", "latest_unlocked", "material_status_id", "orc_split_amount", "invoice_cancelled", "is_stn", "rev_delv_date", "desp_proj_date", "final_branch_clearance_status", "day_book_remarks", "day_book_submitted", "day_book_submitted_date", "day_book_completed", "logistics_submitted", "day_book_completed_date", "mtn_status_id", "recoverable_value", "despatched_dt", "dispatch_intimation", "dispatch_intimation_sent_by", "dispatch_intimation_sent_date", "ho_remarks", "is_critical", "is_priority", "handling_charge_id", "handling_charge_remarks", "is_cancel", "cancel_reason", "ack_sent_mail", "ack_sent_by", "ack_sent_date", "ack_received", "ack_received_date", "transporter_norms", "location", "product_group_category_id", "sold_to_customer_id", "customer_despatched_mail", "is_transit_damage", "packers_id", "packing_cost", "ledger_created", "ledger_created_by", "ledger_created_dt", "payment_clearance_sts_id", "is_refused", "refused_remarks", "ledger_creation_remarks", "logistic_delay_reason_id", "logistic_despatch_reason_id", "stock_update", "freight_cost2", "factory_handling_charge", "stock_available", "billable_month_id", "allocated", "allocated_qty", "projected_billing_dt", "is_pickslip"
    },
    "branches": {"id", "created", "created_by", "modified", "modified_by", "name", "region_id", "include_reports", "targets", "service_include_reports", "state_id", "sales_branch_nickname", "deleted"},
    "product_categories": {"id", "created", "created_by", "modified", "modified_by", "name", "business_line_id", "igst_percent", "cgst_percent", "sgst_percent", "deleted", "product_category_merged_id", "show_in_selection", "product_category_group_id", "code"},
    "business_lines": {"id", "created", "created_by", "modified", "modified_by", "name", "business_group_numbers", "deleted", "org_id"},
    "users": {"id", "created", "created_by", "modified", "modified_by", "username", "password", "deleted", "reports_to_id", "org_id"},
    "companies": {"merge_company_id", "created", "created_by", "modified", "modified_by", "name", "corporate_group_id", "phone_no", "email", "website", "city_id", "district_id", "state_id", "pincode_id", "country_id", "branch_id", "sub_branch_id", "company_type_id", "inclination_id", "size_id", "existing_customer", "remarks", "deleted", "verified", "address1", "address2", "address3", "pan_no", "company_branch_id", "company_branch_name", "gst_no", "is_service_company", "is_head_office", "company_plant_status_id", "company_category_id", "company_location_type_id", "category_segment_id", "is_tcs_applicable", "corporate_sub_group_id", "govt_psu", "key_office", "is_bd", "org_id", "id", "payment_term_id", "credit_action_id", "credit_limit"},
}

# Strict Whitelist of exact permitted joins (table1, table2) -> [(col1, col2), ...]
# Keys MUST be alphabetically sorted tuples for consistent lookup.
JOIN_WHITELIST_EXACT: Dict[Tuple[str, str], list[Tuple[str, str]]] = {
    # Core (OAN Lifecycle)
    ("oan_items", "oans"): [("oan_id", "id")],
    ("oan_clearances", "oans"): [("oan_id", "id")],
    ("oan_item_clearances", "oans"): [("oan_id", "id")],
    ("oan_payments", "oans"): [("oan_id", "id")],
    ("oan_item_clearances", "oan_items"): [("oan_item_id", "id")],

    # Dimensions
    ("branches", "oans"): [("id", "branch_id"), ("id", "sub_branch_id")],
    ("business_lines", "oans"): [("id", "business_line_id")],
    ("oan_items", "product_categories"): [("product_category_id", "id")],
    ("oan_items", "products"): [("product_id", "id")],
    ("oan_items", "product_models"): [("product_model_id", "id")],
    ("business_lines", "oan_item_clearances"): [("id", "business_line_id")],
    ("oan_item_clearances", "products"): [("oan_item_product_id", "id")],
    ("oan_item_clearances", "product_models"): [("oan_item_model_id", "id")],
    ("business_lines", "oan_payments"): [("id", "business_line_id")],
    ("oan_payments", "users"): [("order_collected_by", "id")],
    ("oans", "users"): [("created_by", "id"), ("modified_by", "id")],
    ("companies", "oans"): [("id", "billing_company_id"), ("id", "delivery_company_id")],
}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _normalize_col_ref(col_sql: str) -> str:
    """Strip table alias prefix for comparison: 'op.oan_id' -> 'oan_id'."""
    return col_sql.split(".")[-1]


def _where_condition_exists(select_node: exp.Select, condition_fragment: str) -> bool:
    """
    Returns True if an equivalent condition already exists in the SELECT's
    WHERE clause, preventing duplicate filter injection.
    """
    where = select_node.args.get("where")
    if not where:
        return False
    existing = where.sql(dialect="postgres").lower().replace(" ", "")
    fragment = condition_fragment.lower().replace(" ", "")
    return fragment in existing


def _build_alias_map(parsed_sql: exp.Expression) -> Dict[str, str]:
    """Build alias -> physical table name mapping for the whole AST, including CTEs."""
    alias_to_table: Dict[str, str] = {}
    
    # 1. Physical Tables
    for table_node in parsed_sql.find_all(exp.Table):
        t_name = table_node.name.lower()
        t_alias = (table_node.alias or t_name).lower()
        alias_to_table[t_alias] = t_name
        
    # 2. CTEs (CTEs take precedence over physical tables of the same name in scope)
    for cte in parsed_sql.find_all(exp.CTE):
        cte_name = cte.alias.lower()
        alias_to_table[cte_name] = cte_name
        
    return alias_to_table


def _normalize_unicode_operators(sql: str) -> str:
    """Replaces common unicode math operators with SQL equivalents."""
    return (
        sql.replace("≥", ">=")
        .replace("≤", "<=")
        .replace("≠", "<>")
        .replace("＝", "=")
    )


def normalize_null_checks(parsed_sql: exp.Expression) -> None:
    """
    Normalizes 'NOT x IS NULL' into 'x IS NOT NULL' for canonical Postgres style.
    """
    for not_node in parsed_sql.find_all(exp.Not):
        # Check if child is exp.Is and its expression is exp.Null
        is_node = not_node.find(exp.Is)
        if is_node and isinstance(is_node.expression, exp.Null):
            # Replace 'NOT x IS NULL' with 'x IS NOT NULL'
            new_node = exp.Is(this=is_node.this.copy(), expression=exp.Null())
            new_node.set("not", True)
            not_node.replace(new_node)


def normalize_boolean_expressions(parsed_sql: exp.Expression) -> None:
    """
    Standardizes boolean logic for columns that acts as bit/int flags (deleted, is_cancel, etc).
    Converts T/F literals to 1/0 and ensures correct comparison operators.
    """
    alias_map = _build_alias_map(parsed_sql)

    for condition in parsed_sql.find_all((exp.EQ, exp.NEQ, exp.Is)):
        cols = list(condition.find_all(exp.Column))
        if not cols:
            continue

        col = cols[0]
        col_name = col.name.lower()
        if col_name not in BOOLEAN_EQUIVALENT_COLUMNS:
            continue

        # Look for literal on the other side
        other_side = condition.left if condition.right == col else condition.right
        
        if isinstance(other_side, exp.Boolean):
            val = 1 if other_side.this else 0
            if isinstance(condition, exp.Is):
                # Replace 'IS TRUE' with '= 1'
                new_node = exp.EQ(this=col, expression=exp.Literal.number(val))
                condition.replace(new_node)
            else:
                other_side.replace(exp.Literal.number(val))
        elif isinstance(other_side, exp.Literal) and other_side.is_string:
            s_val = other_side.this.lower()
            if s_val in ('true', 'false', 't', 'f', '1', '0'):
                val = 1 if s_val in ('true', 't', '1') else 0
                other_side.replace(exp.Literal.number(val))


def ensure_expression_aliases(parsed_sql: exp.Expression) -> None:
    """
    Ensures that every expression in the root SELECT list has an explicit alias.
    Prevents anonymous columns in query results.
    """
    for select_node in parsed_sql.find_all(exp.Select):
        for i, expr in enumerate(select_node.expressions):
            # Skip if already aliased
            if isinstance(expr, exp.Alias):
                continue
            # Skip if it's a bare column (Postgres handles these fine)
            if isinstance(expr, exp.Column):
                continue
            # Skip if it's already an 'alias' type or Star
            if isinstance(expr, (exp.Star, exp.Column)):
                continue

            # Assign a deterministic alias: 'result_1', 'result_2', etc.
            # or try to derive a meaningful name from an AggFunc
            new_name = f"result_{i+1}"
            if isinstance(expr, exp.AggFunc):
                agg_name = expr.key
                col_ref = expr.find(exp.Column)
                if col_ref:
                    new_name = f"{agg_name}_{col_ref.name}"
                else:
                    new_name = f"total_{agg_name}"
            
            # Wrap In Alias
            aliased = exp.Alias(this=expr.copy(), alias=exp.Identifier(this=new_name, quoted=False))
            expr.replace(aliased)


# ---------------------------------------------------------------------------
# Validators
# ---------------------------------------------------------------------------

def validate_sql_structure(sql_or_parsed: Union[str, exp.Expression]) -> None:
    """Validates strictly through AST parsing for pure SELECT extraction."""
    if isinstance(sql_or_parsed, str):
        try:
            # Check for multiple statements
            parsed = sqlglot.parse(sql_or_parsed)
        except sqlglot.errors.ParseError as e:
            raise ValueError(f"Policy Violation: SQL fails parsing. {e}")
    else:
        parsed = [sql_or_parsed]

    valid_stmts = [stmt for stmt in parsed if stmt]
    if len(valid_stmts) > 1:
        raise ValueError("Policy Violation: Multiple statements are forbidden.")

    for root_stmt in valid_stmts:
        if not isinstance(root_stmt, exp.Select):
            raise ValueError(f"Policy Violation: Only SELECT queries are permitted.")

        from_args = root_stmt.args.get("from_") or root_stmt.args.get("from")
        if from_args and len(from_args.expressions) > 0:
            raise ValueError("Policy Violation: Multi-table FROM clauses (implicit cross joins) are forbidden. Use explicit JOINs.")

        forbidden_names = [
            "Insert", "Update", "Delete", "Merge", "Create", "Alter", "Drop", "RenameTable", "Truncate",
            "Grant", "Revoke", "Call", "Execute", "Commit", "Rollback", "Into", "Lock", "Command"
        ]
        for fname in forbidden_names:
            fnode_cls = getattr(exp, fname, None)
            if fnode_cls and list(root_stmt.find_all(fnode_cls)):
                raise ValueError(f"Policy Violation: Forbidden operation '{fname}' embedded in query.")


def validate_physical_schema(sql_or_parsed: Union[str, exp.Expression], schema_name: str = "masterdb") -> None:
    """Ensures tables are qualified and exist in registry."""
    if isinstance(sql_or_parsed, str):
        try:
            parsed = sqlglot.parse_one(sql_or_parsed)
        except Exception:
            return
    else:
        parsed = sql_or_parsed

    cte_names = {cte.alias.lower() for cte in parsed.find_all(exp.CTE)}

    for table_node in parsed.find_all(exp.Table):
        name = table_node.name.lower()
        if name in cte_names:
            continue
        
        db = table_node.db.lower() if table_node.db else ""
        
        if name in TABLE_SECURITY_COLUMNS:
            if not db:
                # Force schema prefixing in AST if missing
                table_node.set("db", exp.Identifier(this=schema_name, quoted=False))
            elif db != schema_name:
                raise ValueError(f"Policy Violation: Illegal schema '{db}'. Use '{schema_name}'.")
        else:
            # Table is not in the whitelist
            raise ValueError(f"Policy Violation: Unknown or unauthorized table '{name}' in query.")


def validate_output_whitelist(parsed_sql: exp.Expression) -> None:
    """
    Ensures that every selected column in the final result set is based on whitelisted physical columns.
    """
    alias_map = _build_alias_map(parsed_sql)
    cte_names = {cte.alias.lower() for cte in parsed_sql.find_all(exp.CTE)}

    # We only care about the outermost SELECT expressions for the final result set
    for select_node in parsed_sql.find_all(exp.Select):
        for expr in select_node.expressions:
            for col in expr.find_all(exp.Column):
                table_ref = col.table.lower() if col.table else ""
                if not table_ref:
                    continue # Unqualified columns are usually expressions or CTE references
                
                if table_ref in cte_names:
                    continue # Handled by recursively checking CTE definition
                
                physical_table = alias_map.get(table_ref, table_ref)
                if physical_table in COLUMN_WHITELIST:
                    allowed = COLUMN_WHITELIST[physical_table]
                    col_name = col.name.lower()
                    if col_name not in allowed:
                        # Provide hints for common hallucinated names
                        hints = ""
                        if physical_table == "oans" and col_name in ["total_value", "order_value", "total_order_value"]:
                            hints = ". Did you mean 'oan_bill_amount'?"
                        elif physical_table == "oans" and col_name == "credit_days":
                            hints = ". Did you mean 'payment_terms'?"
                        elif physical_table == "oan_payments" and col_name in ["total_billed", "billed_amount"]:
                            hints = ". Did you mean 'invoice_value'?"
                        elif physical_table == "branches" and col_name == "branch_name":
                            hints = ". Did you mean 'name'?"
                        elif physical_table == "oan_items" and col_name in ["unit_price", "price"]:
                            hints = ". Did you mean 'rate'?"
                        
                        raise ValueError(f"Schema Violation: Column '{col.name}' is not whitelisted for table '{physical_table}'{hints}.")
                elif physical_table not in COLUMN_WHITELIST and table_ref not in ["to_char", "current_date", "coalesce", "round", "cast"]:
                    continue


def validate_column_references(sql_or_parsed: Union[str, exp.Expression]) -> None:
    """
    Validates every table-qualified column reference against the strict
    COLUMN_WHITELIST. Catches hallucinated fields like o.customer_name
    before the query reaches the database.
    """
    if isinstance(sql_or_parsed, str):
        try:
            parsed = sqlglot.parse_one(sql_or_parsed)
        except Exception:
            return
    else:
        parsed = sql_or_parsed

    # CTE names — references to these aren't physical table columns
    cte_names: Set[str] = {cte.alias.lower() for cte in parsed.find_all(exp.CTE)}

    # Build alias -> physical table mapping
    alias_map = _build_alias_map(parsed)

    violations: list[str] = []
    for col in parsed.find_all(exp.Column):
        table_ref = col.table
        if not table_ref:
            continue  # unqualified — skip

        table_ref_lower = table_ref.lower()

        # Skip CTE aliases
        if table_ref_lower in cte_names:
            continue

        # Resolve alias to physical table
        physical_table = alias_map.get(table_ref_lower, table_ref_lower)

        if physical_table not in COLUMN_WHITELIST:
            continue  # Unknown/dimension table — no whitelist entry, skip gracefully

        allowed_cols = COLUMN_WHITELIST[physical_table]
        col_name = col.name.lower()

        if col_name not in allowed_cols:
            hints = ""
            if physical_table == "oans" and col_name in ["total_value", "order_value", "total_order_value"]:
                hints = ". Did you mean 'oan_bill_amount'?"
            elif physical_table == "oans" and col_name == "credit_days":
                hints = ". Did you mean 'payment_terms'?"
            elif physical_table == "oan_payments" and col_name in ["total_billed", "billed_amount"]:
                hints = ". Did you mean 'invoice_value'?"
            elif physical_table == "branches" and col_name == "branch_name":
                hints = ". Did you mean 'name'?"
            elif physical_table == "oan_items" and col_name in ["unit_price", "price"]:
                hints = ". Did you mean 'rate'?"
            violations.append(f"{table_ref}.{col_name} (table: {physical_table}){hints}")

    if violations:
        raise ValueError(
            f"Schema Violation: Hallucinated/invalid column(s) detected: {', '.join(violations)}. "
            f"Check the schema whitelist and use only existing columns."
        )


def validate_join_semantics(parsed_sql: exp.Expression) -> None:
    """
    Enforces the strict whitelist join policy by finding explicit ON clause pairs,
    preventing non-equi joins, asserting comprehensive table connectivity (no floating joins),
    and blocking self-joins.
    """
    alias_to_table: Dict[str, str] = _build_alias_map(parsed_sql)

    for select_scope in parsed_sql.find_all(exp.Select):
        connected_tables = set()

        from_expr = select_scope.args.get("from_") or select_scope.args.get("from")
        if from_expr:
            f_this = from_expr.this
            base_alias_str = None
            if isinstance(f_this, exp.Alias):
                base_alias_str = f_this.alias.lower()
                f_this = f_this.this

            if isinstance(f_this, exp.Table):
                base_name = f_this.name.lower()
                base_alias = base_alias_str or (f_this.alias.lower() if f_this.alias else base_name)
                table_mapped = alias_to_table.get(base_alias, base_alias)
                connected_tables.add(table_mapped)

        for join_node in select_scope.args.get("joins", []):
            right_table = None
            j_target = join_node.this
            if isinstance(j_target, exp.Table):
                right_table = j_target.name.lower()
            elif isinstance(j_target, exp.Alias) and isinstance(j_target.this, exp.Table):
                right_table = j_target.this.name.lower()

            if not right_table:
                continue

            if right_table in connected_tables:
                raise ValueError(f"Policy Violation: Self-joins on '{right_table}' are not allowed unless explicitly whitelisted.")

            on_clause = join_node.args.get("on")
            if not on_clause:
                raise ValueError(f"Policy Violation: Join involving '{right_table}' is missing an ON clause.")

            cross_table_links = []
            join_links_to_connected = False

            relational_types = (exp.EQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.NEQ, exp.Like, exp.ILike)
            for condition in on_clause.find_all(relational_types):
                cols_involved = list(condition.find_all(exp.Column))
                tables_in_cond = {
                    alias_to_table.get(c.table.lower(), c.table.lower())
                    for c in cols_involved if c.table
                }

                if len(tables_in_cond) > 1 and right_table in tables_in_cond:
                    other_tables = tables_in_cond - {right_table}
                    if connected_tables.intersection(other_tables):
                        join_links_to_connected = True

                    if not isinstance(condition, exp.EQ):
                        raise ValueError(f"Policy Violation: Non-equi join condition '{condition}' is strictly forbidden between tables.")

                    if isinstance(condition.left, exp.Column) and isinstance(condition.right, exp.Column):
                        t1 = alias_to_table.get(condition.left.table.lower(), condition.left.table.lower())
                        t2 = alias_to_table.get(condition.right.table.lower(), condition.right.table.lower())
                        cross_table_links.append({
                            t1: condition.left.name.lower(),
                            t2: condition.right.name.lower()
                        })
                    else:
                        raise ValueError(f"Policy Violation: Complex cross-table join condition '{condition}' is forbidden. Use simple equality.")

            if not join_links_to_connected:
                raise ValueError(f"Policy Violation: Floating join detected. Table '{right_table}' does not connect to any existing tables in the query graph.")

            if not cross_table_links:
                raise ValueError(f"Policy Violation: Join involving '{right_table}' must use explicit cross-table equality in ON clause.")

            cte_names = {cte.alias.lower() for cte in parsed_sql.find_all(exp.CTE)}

            for eq_map in cross_table_links:
                tables = sorted(list(eq_map.keys()))
                if tables[0] in cte_names or tables[1] in cte_names:
                    continue  

                pair = tuple(tables)
                if pair not in JOIN_WHITELIST_EXACT:
                    raise ValueError(f"Policy Violation: Join between '{tables[0]}' and '{tables[1]}' is NOT whitelisted.")

                allowed_pairs = JOIN_WHITELIST_EXACT[pair]
                col1 = eq_map[tables[0]]
                col2 = eq_map[tables[1]]

                if (col1, col2) not in allowed_pairs and (col2, col1) not in allowed_pairs:
                    raise ValueError(f"Policy Violation: Join condition '{tables[0]}.{col1} = {tables[1]}.{col2}' is not an approved FK relationship.")

            connected_tables.add(right_table)


def validate_select_expressions(parsed_sql: exp.Expression) -> None:
    """Blocks selecting protected columns."""
    for select_node in parsed_sql.find_all(exp.Select):
        for expr in select_node.expressions:
            for col in expr.find_all(exp.Column):
                name = col.name.lower()
                if name in ["deleted", "org_id", "password", "salt"]:
                    raise ValueError(f"Policy Violation: Selecting protected internal column '{name}' is strictly forbidden.")


def validate_group_by(parsed_sql: exp.Expression) -> None:
    """
    Enforces Postgres STRICT grouping for aggregated queries.
    """
    for select_node in parsed_sql.find_all(exp.Select):
        direct_aggs = []
        for expr in select_node.expressions:
            for agg in expr.find_all(exp.AggFunc):
                parent = agg.parent
                inside_nested = False
                while parent and parent != expr:
                    if isinstance(parent, (exp.Select, exp.Subquery)):
                        inside_nested = True
                        break
                    parent = parent.parent
                if not inside_nested:
                    direct_aggs.append(agg)

        if not direct_aggs:
            continue  

        group_exprs = select_node.args.get("group")
        group_cols_qualified: Set[str] = set()
        group_cols_bare: Set[str] = set()

        if group_exprs:
            for expr in group_exprs.expressions:
                # Resolve SELECT aliases used in the GROUP BY clause
                if isinstance(expr, exp.Column):
                    alias_name = expr.name.lower()
                    for select_expr in select_node.expressions:
                        if isinstance(select_expr, exp.Alias) and select_expr.alias.lower() == alias_name:
                            # It matches an alias; add underlying physical columns
                            for c in select_expr.find_all(exp.Column):
                                col_sql = c.sql(dialect="postgres").lower()
                                group_cols_qualified.add(col_sql)
                                group_cols_bare.add(_normalize_col_ref(col_sql))
                            break

                for c in expr.find_all(exp.Column):
                    col_sql = c.sql(dialect="postgres").lower()
                    group_cols_qualified.add(col_sql)
                    group_cols_bare.add(_normalize_col_ref(col_sql))

                if isinstance(expr, exp.Literal) and expr.is_int:
                    try:
                        idx = int(expr.this) - 1
                        if 0 <= idx < len(select_node.expressions):
                            for c in select_node.expressions[idx].find_all(exp.Column):
                                col_sql = c.sql(dialect="postgres").lower()
                                group_cols_qualified.add(col_sql)
                                group_cols_bare.add(_normalize_col_ref(col_sql))
                    except Exception:
                        pass

        select_cols_qualified: Set[str] = set()
        select_cols_bare: Set[str] = set()

        for expr in select_node.expressions:
            if isinstance(expr, exp.AggFunc):
                continue

            for c in expr.find_all(exp.Column):
                parent = c.parent
                is_agg_nested = False
                while parent and parent != select_node:
                    if isinstance(parent, (exp.AggFunc, exp.Select, exp.Subquery)):
                        is_agg_nested = True
                        break
                    parent = parent.parent

                if not is_agg_nested:
                    col_sql = c.sql(dialect="postgres").lower()
                    select_cols_qualified.add(col_sql)
                    select_cols_bare.add(_normalize_col_ref(col_sql))

        missing_bare = select_cols_bare - group_cols_bare
        if missing_bare:
            missing_qualified = select_cols_qualified - group_cols_qualified
            if missing_qualified:
                raise ValueError(
                    f"Syntax Violation: Query contains aggregations but standalone "
                    f"columns {missing_bare} are missing from GROUP BY."
                )


def validate_aggregation_grain(parsed_sql: exp.Expression) -> None:
    """Intelligently checks grains."""
    for select_scope in parsed_sql.find_all(exp.Select):
        tables_in_scope = set()
        from_expr = select_scope.args.get("from_") or select_scope.args.get("from")
        if from_expr and getattr(from_expr.this, "name", None):
            tables_in_scope.add(from_expr.this.name.lower())
        for j in select_scope.args.get("joins", []):
            if getattr(j.this, "name", None):
                tables_in_scope.add(j.this.name.lower())

        grains = {TABLE_GRAINS.get(t) for t in tables_in_scope if t in TABLE_GRAINS}
        scope_agg = False
        if select_scope.args.get("group") or any(expr.find(exp.AggFunc) for expr in select_scope.expressions):
            scope_agg = True

        if scope_agg:
            if "item" in grains and "payment" in grains:
                raise ValueError("Policy Violation (FANOUT_RISK): Item-grain and Payment-grain tables cannot be aggregated together.")
            if "item_workflow" in grains and "payment" in grains:
                raise ValueError("Policy Violation (FANOUT_RISK): Item Workflow-grain and Payment-grain tables cannot be aggregated together.")


def apply_complexity_guard(sql: str, max_joins: int = 5) -> None:
    """Checks for runaway complexity."""
    try:
        parsed = sqlglot.parse_one(sql)
    except Exception:
        return
    joins = list(parsed.find_all(exp.Join))
    if len(joins) > max_joins:
        raise ValueError(f"Policy Violation: Query exceeds complexity limit ({len(joins)} joins).")


def enforce_semantic_rules(sql: str, question: str) -> None:
    """Domain correctness rules."""
    sql_lower = sql.lower()
    q = question.lower()
    if any(kw in q for kw in ["billed", "invoice", "invoiced"]):
        if "oan_payments" not in sql_lower and "invoice_amount" not in sql_lower:
            raise ValueError("Policy Violation: Queries about 'billing' must use 'oan_payments'.")
    if "delivered" in q and not any(kw in q for kw in ["no", "not"]):
        if "actual_delv_date" not in sql_lower:
             raise ValueError("Policy Violation: 'delivered' intent MUST reference 'actual_delv_date'.")
    if any(kw in q for kw in ["order value", "po value"]):
        if "oan_bill_amount" not in sql_lower:
            raise ValueError("Policy Violation: Use 'oan_bill_amount' for overall order value.")


def auto_fix_null_logic(sql: str, question: str) -> str:
    """Auto-fix reverse NULL logic."""
    q = question.lower()
    positive_keywords = ["delivered", "dispatched", "shipped", "has", "have"]
    negative_keywords = ["no", "not", "without", "yet"]
    if any(kw in q for kw in positive_keywords) and not any(kw in q for kw in negative_keywords):
        if "is null" in sql.lower():
            return re.sub(r"(?i)\s+is\s+null\b", " IS NOT NULL", sql)
    return sql


def apply_sql_policy(sql: str, org_id: Union[int, str] = 1, schema_name: str = "masterdb") -> str:
    """Apply all policies."""
    sql = _normalize_unicode_operators(sql)
    try:
        parsed = sqlglot.parse_one(sql)
    except Exception:
        return sql
    validate_physical_schema(parsed, schema_name=schema_name)
    normalize_boolean_expressions(parsed)
    normalize_null_checks(parsed)
    ensure_expression_aliases(parsed)
    validate_output_whitelist(parsed)
    validate_column_references(parsed)
    validate_join_semantics(parsed)
    validate_select_expressions(parsed)
    validate_group_by(parsed)
    validate_aggregation_grain(parsed)
    return parsed.sql(dialect="postgres")


def force_limit_enforcement(sql: str, question: str = "", default_limit: int = 100, max_hard_limit: int = 10000) -> str:
    """Enforce limits."""
    try:
        parsed = sqlglot.parse_one(sql)
    except Exception:
        return sql
    if not isinstance(parsed, exp.Select):
        return sql
    if parsed.args.get("limit"):
        return sql
    parsed.limit(default_limit, copy=False)
    return parsed.sql(dialect="postgres")