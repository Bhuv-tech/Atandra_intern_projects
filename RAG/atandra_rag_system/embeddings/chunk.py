# chunk.py

SCHEMA_NAME = "masterdb"

RAG_CONFIG = {
    "filter_metadata": {"schema": SCHEMA_NAME},
    "always_include": [
        "global_sql_policy",
    ],
    "category_specific": {
        "billing": ["oan_billing_payment_logic", "oan_payments_schema"],
        "shipping": ["oan_shipping_execution_logic", "oan_item_clearances_schema"],
        "items": ["oan_items_schema"],
        "comprehensive": [
            "oan_domain_rules", "oan_cross_grain_logic", "oan_items_schema", 
            "branches_schema", "categories_schema", "groups_schema", "users_schema", "companies_schema"
        ],
    }
}

JOIN_MAPPINGS = {
    "oans": {
        "oan_items": "o.id = oi.oan_id",
        "oan_clearances": "o.id = oc.oan_id",
        "oan_item_clearances": "o.id = oic.oan_id",
        "oan_payments": "o.id = op.oan_id",
        "branches": "o.branch_id = b.id",
        "business_lines": "o.business_line_id = bl.id",
        "companies": "o.billing_company_id = c.id",
        "users": "o.created_by = u.id",
        "sold_to_customer": "o.sold_to_customer_id = companies.id",
    },
    "oan_items": {
        "oans": "oi.oan_id = o.id",
        "oan_item_clearances": "oi.id = oic.oan_item_id",
        "product_categories": "oi.product_category_id = pc.id",
        "products": "oi.product_id = p.id",
    },
    "oan_clearances": {
        "oans": "oc.oan_id = o.id",
    },
    "oan_item_clearances": {
        "oans": "oic.oan_id = o.id",
        "oan_items": "oic.oan_item_id = oi.id",
    },
    "oan_payments": {
        "oans": "op.oan_id = o.id",
        "users": "op.order_collected_by = u.id",
    },
    "companies": {
        "oans": "c.id = o.billing_company_id",
        "category_segments": "c.category_segment_id = cs.id",
    }
}

GLOBAL_SQL_POLICY = f"""
GLOBAL SQL POLICY

SCHEMA:
- Use only tables from {SCHEMA_NAME}
- Use ILIKE for string comparisons in natural language queries.

NATURAL LANGUAGE DICTIONARY (CRITICAL MAPPING):
- "customer" / "buyer" / "client" -> {SCHEMA_NAME}.companies (Join via oans.billing_company_id = companies.id OR oans.sold_to_customer_id = companies.id)
- "manager" / "staff" / "user" / "creator" -> {SCHEMA_NAME}.users (Join via oans.created_by = users.id)
- "order value" / "PO value" -> {SCHEMA_NAME}.oans.oan_bill_amount
- "billed amount" / "invoice value" -> {SCHEMA_NAME}.oan_payments.invoice_value
- "collected amount" / "received" -> {SCHEMA_NAME}.oan_payments.collected
- "outstanding" / "balance" -> {SCHEMA_NAME}.oan_payments.balance
- "delivered date" -> {SCHEMA_NAME}.oan_item_clearances.actual_delv_date
- "despatched date" -> {SCHEMA_NAME}.oan_item_clearances.despatched_dt
- "docket number" -> {SCHEMA_NAME}.oan_item_clearances.docket_no
- "production status" -> {SCHEMA_NAME}.oan_item_clearances.production_status_id (Use ILIKE on payment_terms or join description tables if available)
- "GST number" -> {SCHEMA_NAME}.companies.gst_no
- "Pan number" -> {SCHEMA_NAME}.companies.pan_no
- "billing address" -> {SCHEMA_NAME}.companies.address1, address2, address3
- "company code" -> {SCHEMA_NAME}.companies.code
- "company type" -> {SCHEMA_NAME}.companies.company_type_id

PERMITTED QUERY TYPE:
- Only SELECT queries. Use readable aliases (e.g. o, oi, op, c).
- Explicit JOINs only.
- ❗ Never combine IS NULL with comparison operators (>, <, =) on the same column.

JOIN DIMENSIONS:
- {SCHEMA_NAME}.oans.branch_id -> {SCHEMA_NAME}.branches.id
- {SCHEMA_NAME}.oan_items.product_category_id -> {SCHEMA_NAME}.product_categories.id
- {SCHEMA_NAME}.oans.business_line_id -> {SCHEMA_NAME}.business_lines.id
"""

OAN_DOMAIN_RULES = f"""
DOMAIN: CRM ANALYTICS (ORDERS, PAYMENTS, LOGISTICS)
- Root Table: {SCHEMA_NAME}.oans
- Detail Table: {SCHEMA_NAME}.oan_items
- Logistics Table: {SCHEMA_NAME}.oan_item_clearances
- Payment Table: {SCHEMA_NAME}.oan_payments
"""

CROSS_GRAIN_LOGIC_CHUNK = f"""
DOMAIN LOGIC: CROSS-GRAIN QUERIES
Identify "dispatched" but "unbilled" orders:
SELECT o.oan_no FROM {SCHEMA_NAME}.oans o 
JOIN {SCHEMA_NAME}.oan_item_clearances oic ON o.id = oic.oan_id AND oic.despatched_dt IS NOT NULL
LEFT JOIN {SCHEMA_NAME}.oan_payments op ON o.id = op.oan_id AND op.invoice_no IS NOT NULL
WHERE op.oan_id IS NULL AND o.deleted::int = 0;
"""

BILLING_PAYMENT_LOGIC_CHUNK = f"DOMAIN LOGIC: BILLING / COLLECTION / OUTSTANDING. Use {SCHEMA_NAME}.oan_payments."
SHIPPING_EXECUTION_LOGIC_CHUNK = f"DOMAIN LOGIC: SHIPPING / DISPATCH / DELIVERY. Use {SCHEMA_NAME}.oan_item_clearances."

# FULL SCHEMAS (Extracted from Database)
OANS_SCHEMA_CHUNK = f"TABLE: {SCHEMA_NAME}.oans\nCOLUMNS: id, created, created_by, modified, modified_by, user_id, financial_year_id, quarter_id, oan_month_year, oan_status, oan_no, type_of_order, purchase_order_no, purchase_order_date, branch_id, sub_branch_id, billing_type, prospect_comp_id, billing_company_id, billing_person_id, shipping_person_id, delivery_company_id, concessional_form_excise, concessional_form_sales_tax, oan_sp_amount, pnf_charges, pnf_per, gst_pnf_charges, ed_rate, education_cess_rate, sandh_cess, sales_tax_rate, service_tax_rate, freight_charges, freight_per, gst_freight_charges, igst_tax_value, cgst_tax_value, sgst_tax_value, ugst_tax_value, tax_id, tax1, tax2, tax3, tax4, tax5, tax6, tax7, oan_bill_amount, dealer_id, orc_amount, net_sale_price, road_permit_declaration_form, delivery_schedule, payment_terms, billing_instructions, guarantee, delivery_despatch_instructions, technical_instructions, insurance_details, freight_paid_or_to_pay, orc_accepted_by, orc_accepted_date, proforma_invoice_no, proforma_invoice_date, remarks, vendor_code, preferred_transporter, door_or_godown_delivery, octroi_limits, store_code, octroi_paid_by, order_collected_by, sector, segment_id, sub_segment_id, prepared_by, prepared_date, checked_date, checked_by, verified_by, verified_date, oan_rev_no, prs_rev_no, increment_prs_no, revised_date, revised_by, under_revision, verified, deleted, sent_to_factory, erp_verified, schdt1, schqty1, schdt2, schqty2, schdt3, schqty3, inserted, oan_date, oan_locked, oan_locked_datetime, oan_locked_by, oan_unlocked_datetime, oan_unlocked_by, oan_unlocked, send_thanks_email, mail_sent_by, mail_sent_datetime, spec_template_id, is_mtn, is_gst_oan, business_line_id, guarantee_id, pre_delivery_time, ld, br_clear_id, ins_req_id, accessories, test_req_id, oil_cap_qte, oil_supplied_by, oil_amount, less_orc, po_req_id, gst_ack_id, if_spl_id, oan_pay_opt_id, is_po_verified, po_verified_by, po_verified_date, br_clear_prod_id, po_clearence_give_prod_id, po_clearence_given_bill_id, is_po_clearence_prod, is_po_clearence_bill, warranty_cost, freight_cost, additional_accessories, existing_customer, production_deleted, tender_speification, drawing_no, reference_no, po, revised_po, is_stn, bankletter_send_mail, tcs_tax_percentage, tcs_tax_value, pbg_value, concession_value, bankletter_sent_date, bankletter_sent_by, bank_changed, bank_confirmed_by, revised_payment_terms, revised_payment_access, mtn_type_id, previous_oan_no, app_type_id, projected_return_dt, ho_verified, ho_verified_by, ho_verified_date, is_error, error_by, oan_remarks, error_date, checked, oem_brand, machine_model, ledger_created, ledger_created_by, ledger_created_dt, payment_clearance_sts_id, revised_payment_terms_dt, concessional_tax_for_exemption, sold_to_customer_id, inv_submission_type_id, inv_submit_on, vp_verified, vp_verified_by, vp_verified_date, ho_verification, booking_date, is_ems_project, project_id, po_value, payment_term_remarks, is_admin_cleared, payment_category_id, is_orc_checked, orc_checked_by, orc_checked_date, ledger_remarks, payment_clr_remarks, ledger_issue_id, payt_clr_dt, payt_clr_by, ups_site_clearance_mail, ups_site_clr_mail_sent_by, ups_site_clr_mail_sent_dt, is_ups_site_clr_doc, quote_id, tax_option, secondary_customer, tertiary_customer, payment_term_id, payment_option_id, warranty_option_id, move_to_approval, po_payment_terms, rejection_remarks, is_rejected, rejected_by, rejected_date, checked_remarks, ho_verified_remarks, vp_verified_remarks, verified_remarks, bm_guarantee_verified, is_caution_approval, rc_id, vp1_verified, vp1_verified_by, vp1_verified_date, vp1_verified_remarks"

OAN_ITEMS_SCHEMA_CHUNK = f"TABLE: {SCHEMA_NAME}.oan_items\nCOLUMNS: id, item_sl_no, created, created_by, modified, modified_by, user_id, company_id, oan_id, ordered_item_id, hs_st_code_id, business_line_id, product_category_id, product_id, product_model_id, erp_code_id, erp_code_suffix, erp_code_verified, erp_code_verified_by, erp_code_verified_date, rate, discount, quantity, amount, discount_amount, description, required_delivery_date, orc_item_selected, dealer_discount, branch_id, deleted, product_verified, spare2, spare4, spare5, spare6, spare7, prs_status_id, inserted, exported, exported_dt_time, store_code_id, cancelled, erp_product_classification_id, js_upload, bom_upload, ed_upload, md_upload, guarantee_id, is_projects, sub_project_id, is_subproject, sub_project_nickname, site_id, site_project_no, product_group_category_id, ups_remarks, is_accessory, tax_value, tax_percentage, tax_type_id, product_type, service_product, payment_term_id, po_payment_terms"

OAN_PAYMENTS_SCHEMA_CHUNK = f"TABLE: {SCHEMA_NAME}.oan_payments\nCOLUMNS: id, created, created_by, modified, modified_by, financial_year_id, oan_id, oan_no, spoan_no, oan_date, business_line_id, sp_company, comp_branch, buyer, verified, oan_amount, branch_id, department_id, status_billing_id, order_collected_by, invoice_no, invoice_date, invoice_value, tds, collected, balance, adj_entry, voucher_no, credit_received, payment_terms, due_date, payment_status_id, remarks, exp_date, collection_date, collection_month, mode_payment_id, os_day_category, adv_credit_recv_dt, adv_clct_dt, copy_row, po_no, po_date, delivery_date, installation_clearance_date, installation_date, bill_sent_date, report_no, ifm, deleted, sp_amount, sub_branch_id, deposit_date, deposit_month, invoice_type_id, amc_spm_from, amc_spm_to, sent_to_accounts, insertion_type, service_payment_terms, docket_no, docket_date, transporter_name_id, credit_received_month, spares, amc_calibration_service_visit, others, payment_txn_type_id, cheque_no, cheque_date, bank_name, balance_verified, balance_verified_date, balance_verified_by, ho_admin_remarks, gst_percentage, tax_value, week_of_year, vp_remarks, location, logistics_split_amount, orc_payable, remove, state_id, inv_to_br, sc_to_cust, hc_to_cust, inv_delv_dt, is_caution, merged_company_id, due_date_basis_id, dd_days, write_off, write_off_status_id, write_off_remarks, completed_date, invoice_submission_type_id, is_pbg, day_book_remarks, day_book_submited, day_book_submited_date, day_book_completed, is_history, handling_charges, is_exp_edit, pbg_exp_dt, mail_sent, mail_sent_by, mail_sent_date, pbg_ret_remarks, scn_no, pbg_remarks, pbg_payment_status_id, pbg_handled_by, pbg_type_id, pbg_add, cost_code, inward_no, credit_note, tds_adj, delivery_intimation, delivery_intimation_sent_by, delivery_intimation_sent_date, cleared_caution, branch_payment_sts_id, bill_submission_reason, receipt_sent, receipt_sent_by, receipt_sent_dt, receipt_sent_cnt, escalation_user_id, delivery_delay_reason_id, bill_submission_criteria_id, is_corp_doc_status, corp_mail_sent, corp_mail_sent_by, corp_mail_sent_date, vp_comments, bm_comments, advance_amount, buy_back_amount, write_off_amount, cheque_pdc, permanent_caution"

OAN_CLEARANCES_SCHEMA_CHUNK = f"TABLE: {SCHEMA_NAME}.oan_clearances\nCOLUMNS: id, user_id, created, created_by, modified, modified_by, company_id, oan_date, oan_no, oan_rev_no, branch_id, sub_branch_id, oan_amount, oan_sp_amount, payment_terms_id, finance_remarks, dox_remarks, oan_id, deleted, oan_closed, dox_clearance_status_id, oan_item_category_id, oan_locked, oan_locked_datetime, oan_locked_by, oan_unlocked_datetime, oan_unlocked_by, oan_unlocked, unlock_oan, oan_deleted, fin_clearance_status_id, oan_verified_date, ho_clearance_date, ho_clearance_days, prod_unlock, payment_terms, order_collected_by, segment_id, sub_segment_id, delivery_company_id, po_no, po_date, guarantee_id, financial_year_id, retain_prd_det, drawing_det, revised_payment_terms"

OAN_ITEM_CLEARANCES_SCHEMA_CHUNK = f"TABLE: {SCHEMA_NAME}.oan_item_clearances\nCOLUMNS: id, user_id, created, created_by, modified, modified_by, oan_id, oan_item_id, oan_item_product_id, oan_item_model_id, oan_item_quantity, oan_item_amount, oan_item_drg_rev_no, deviations, engg_remarks, branch_remarks, engg_clearance, dox_clearance, production_status_id, oan_days, delay_days, fg_days, lead_time, invoice_no, invoice_date, invoice_amount, transporter_name_id, freight_basis_id, docket_no, docket_date, logistics_remarks, packing_condition_remarks, transit_damage_remarks, transit_damage_value, transit_damage_no, send_email, copy_row, production_planning_remarks, deleted, parent_oan_item_clerance_id, po_oan_matched, root_item, oan_item_deleted, oan_closed, engg_clearance_oan_item, delivery_type_id, branch_clearance, oan_item_category_id, oan_item_lock, business_line_id, delv_reqd_date, actual_delv_date, delv_comm_date, production_plan_date, production_finished_date, actual_start_date, actual_fin_date, freight_amount, weight, oan_item_drg_date, split_oan_item_quantity, cod, engg_clearance_status_id, branch_clearance_status_id, billing_status_id, split_invoice, logistics_split_quantities, logistics_split_amount, logistics_deleted_id, logistics_split_qty, logistics_deleted, oan_item_drg_no, branch_prioritiy_id, oan_status_id, finance_clearance, packing_type_id, overall_clearance_status, erp_code_id, cabinet, cabinet_vendor, cabinet_exp_date, variac, variac_vendor, variac_exp_date, oan_verified_lead_time, oan_verified_date, engg_clearance_date, engg_clearance_days, branch_clearance_days, production_days, prod_unlock, dispatch_days, planned_week, packing_status, testing_status, packing_date, bbt_it, production_stages_id, dispatch_status, prd_lead_time, exp_prd_fin_date, plan_week, logistics_plan_week, prd_week_number, logistics_week_number, mech_assembly, line_assembly, first_level_testing, fqc, ca, packing, total_time, material_exp_date, estimated_delv_date, freight_percentage, prd_line_id, billing_issue, serial_no, mail_sent_by, mail_sent_datetime, mail_sent_by_after_month, mail_sent_datetime_after_month, send_thanks_email_after_month, mail_sent_by_after_6month, mail_sent_datetime_after_6month, send_thanks_email_after_6month, mail_sent_by_after_11month, mail_sent_datetime_after_11month, send_thanks_email_after_11month, due_date, bom, co, select_row, rp_no, wb_received_date, wb_expiry_date, days_for_disp_delv, prd_split_amount, contract_days, extra_from_contract_days, contract_freight_cost, actual_freight_cost, difference_freight_amnt, correct, swap_operation, waybill_required, jj_no, city_id, district_id, state_id, transporter_mode_id, length_consignment, breadth_consignment, height_consignment, is_crn, is_mtn, unloading_charges, request_date, actual_charges_paid, region, volume_weight, not_to_send_mails, invoice_entered_date, lr_entered_date, invoice_modified_date, lr_modified_date, despatched_send_mail, despatched_mail_time_date, ho_status_id, latest_unlocked, material_status_id, orc_split_amount, invoice_cancelled, is_stn, rev_delv_date, desp_proj_date, final_branch_clearance_status, day_book_remarks, day_book_submitted, day_book_submitted_date, day_book_completed, logistics_submitted, day_book_completed_date, mtn_status_id, recoverable_value, despatched_dt, dispatch_intimation, dispatch_intimation_sent_by, dispatch_intimation_sent_date, ho_remarks, is_critical, is_priority, handling_charge_id, handling_charge_remarks, is_cancel, cancel_reason, ack_sent_mail, ack_sent_by, ack_sent_date, ack_received, ack_received_date, transporter_norms, location, product_group_category_id, sold_to_customer_id, customer_despatched_mail, is_transit_damage, packers_id, packing_cost, ledger_created, ledger_created_by, ledger_created_dt, payment_clearance_sts_id, is_refused, refused_remarks, ledger_creation_remarks, logistic_delay_reason_id, logistic_despatch_reason_id, stock_update, freight_cost2, factory_handling_charge, stock_available, billable_month_id, allocated, allocated_qty, projected_billing_dt, is_pickslip"

BRANCHES_SCHEMA_CHUNK = f"TABLE: {SCHEMA_NAME}.branches\nCOLUMNS: id, name, region_id, sales_branch_nickname, deleted\nNOTE: 'name' contains branch nicknames like 'EMS-HO'."
PRODUCT_CATEGORIES_SCHEMA_CHUNK = f"TABLE: {SCHEMA_NAME}.product_categories\nCOLUMNS: id, name, business_line_id, igst_percent, cgst_percent, sgst_percent, code, deleted\nNOTE: The column for category name is 'name'."
BUSINESS_LINES_SCHEMA_CHUNK = f"TABLE: {SCHEMA_NAME}.business_lines\nCOLUMNS: id, name, deleted\nNOTE: 'name' contains 'EMS', 'PCE', 'UPS'."
USERS_SCHEMA_CHUNK = f"TABLE: {SCHEMA_NAME}.users\nCOLUMNS: id, username, deleted"
COMPANIES_SCHEMA_CHUNK = f"TABLE: {SCHEMA_NAME}.companies\nCOLUMNS: id, name, code, phone_no, email, pan_no, gst_no, address1, address2, address3, city_id, state_id, existing_customer, deleted, categories_segment_id, company_type_id"

CHUNKS = [
    {"chunk_id": "global_sql_policy", "type": "policy", "domain": "global", "schema": SCHEMA_NAME, "always_inject": True, "tables": [], "content": GLOBAL_SQL_POLICY},
    {"chunk_id": "oan_domain_rules", "type": "domain", "domain": "oan", "schema": SCHEMA_NAME, "always_inject": False, "tables": [f"{SCHEMA_NAME}.oans"], "content": OAN_DOMAIN_RULES},
    {"chunk_id": "oan_cross_grain_logic", "type": "domain_logic", "domain": "cross_grain", "schema": SCHEMA_NAME, "always_inject": False, "tables": [f"{SCHEMA_NAME}.oans"], "content": CROSS_GRAIN_LOGIC_CHUNK},
    {"chunk_id": "oans_schema", "type": "schema", "domain": "oan", "schema": SCHEMA_NAME, "always_inject": False, "tables": [f"{SCHEMA_NAME}.oans"], "content": OANS_SCHEMA_CHUNK},
    {"chunk_id": "oan_items_schema", "type": "schema", "domain": "oan", "schema": SCHEMA_NAME, "always_inject": False, "tables": [f"{SCHEMA_NAME}.oan_items"], "content": OAN_ITEMS_SCHEMA_CHUNK},
    {"chunk_id": "oan_payments_schema", "type": "schema", "domain": "oan", "schema": SCHEMA_NAME, "always_inject": False, "tables": [f"{SCHEMA_NAME}.oan_payments"], "content": OAN_PAYMENTS_SCHEMA_CHUNK},
    {"chunk_id": "oan_clearances_schema", "type": "schema", "domain": "oan", "schema": SCHEMA_NAME, "always_inject": False, "tables": [f"{SCHEMA_NAME}.oan_clearances"], "content": OAN_CLEARANCES_SCHEMA_CHUNK},
    {"chunk_id": "oan_item_clearances_schema", "type": "schema", "domain": "oan", "schema": SCHEMA_NAME, "always_inject": False, "tables": [f"{SCHEMA_NAME}.oan_item_clearances"], "content": OAN_ITEM_CLEARANCES_SCHEMA_CHUNK},
    {"chunk_id": "branches_schema", "type": "schema", "domain": "dimensions", "schema": SCHEMA_NAME, "always_inject": False, "tables": [f"{SCHEMA_NAME}.branches"], "content": BRANCHES_SCHEMA_CHUNK},
    {"chunk_id": "categories_schema", "type": "schema", "domain": "dimensions", "schema": SCHEMA_NAME, "always_inject": False, "tables": [f"{SCHEMA_NAME}.product_categories"], "content": PRODUCT_CATEGORIES_SCHEMA_CHUNK},
    {"chunk_id": "groups_schema", "type": "schema", "domain": "dimensions", "schema": SCHEMA_NAME, "always_inject": False, "tables": [f"{SCHEMA_NAME}.business_lines"], "content": BUSINESS_LINES_SCHEMA_CHUNK},
    {"chunk_id": "users_schema", "type": "schema", "domain": "dimensions", "schema": SCHEMA_NAME, "always_inject": False, "tables": [f"{SCHEMA_NAME}.users"], "content": USERS_SCHEMA_CHUNK},
    {"chunk_id": "companies_schema", "type": "schema", "domain": "dimensions", "schema": SCHEMA_NAME, "always_inject": False, "tables": [f"{SCHEMA_NAME}.companies"], "content": COMPANIES_SCHEMA_CHUNK},
]

def get_chunks():
    return CHUNKS