# Variable patterns in the mapped dictionaries

8348 rows, 24 studies. Pattern = what the variable is; sub-patterns = how it is written / decomposed.

| Pattern | Rows | Studies | Top domains |
|---|---|---|---|
| lab_value | 1213 | 20 | measurement 1213 |
| drug_use_status | 1188 | 18 | drug_exposure 1188 |
| drug_dose_regimen | 935 | 10 | drug_exposure 935 |
| imaging_ecg_measurement | 698 | 17 | measurement 698 |
| event_outcome_followup | 570 | 17 | observation 394, condition_occurrence 140, observation_period 16 |
| condition_presence_history | 479 | 19 | condition_occurrence 440, condition_era 39 |
| unit_choice_or_other_unit | 435 | 9 | drug_exposure 242, measurement 171, observation 12 |
| questionnaire_item | 379 | 10 | observation 221, measurement 158 |
| vital_anthropometric | 332 | 22 | measurement 332 |
| clinical_sign_symptom | 318 | 18 | observation 235, measurement 83 |
| lifestyle | 317 | 18 | observation 291, measurement 26 |
| measurement_other | 235 | 19 | measurement 235 |
| date_time_field | 211 | 20 | observation_period 66, observation 54, condition_occurrence 39 |
| observation_other | 148 | 16 | observation 148 |
| score_scale_classification | 130 | 20 | measurement 94, observation 35, visit_occurrence 1 |
| family_history | 110 | 8 | observation 76, measurement 9, condition_occurrence 9 |
| reference_range | 108 | 3 | measurement 108 |
| demographics | 100 | 24 | person 81, measurement 11, observation 8 |
| admin_identifier | 99 | 16 | observation 44, person 22, visit_occurrence 14 |
| visit_period | 72 | 8 | visit_occurrence 42, observation_period 30 |
| death_cause | 63 | 7 | observation 41, death 22 |
| condition_onset_age_date | 43 | 9 | condition_occurrence 39, condition_era 4 |
| procedure_device | 40 | 7 | procedure_occurrence 35, device_exposure 5 |
| functional_test | 37 | 5 | measurement 26, observation 9, visit_occurrence 2 |
| drug_change_reason | 32 | 1 | drug_exposure 32 |
| adherence | 24 | 3 | observation 24 |
| condition_type_severity | 20 | 5 | condition_occurrence 20 |
| drug_dates_duration | 12 | 5 | drug_exposure 12 |

## lab_value (1213)

- **ctx_classes**: - 1154, clinical_concept 47, clinical_concept|temporal 6, statistic 4, sequence 1, unit_meta 1
- **category_type**: - 1185, binary_yes_no 16, nominal_few 11, nominal_many 1
- **coding_style**: - 1185, numeric_0_or_1_based 21, text_codes 4, other_codes 2, labels_only 1
- **unit_class**: concentration 890, - 140, percent 129, other_unit 31, length_area_volume 22, duration 1
- **visit_style**: baseline_word 340, visit_k_over_months 261, visit_k 177, visit_date 169, month_n 149, follow_up_n 99
- **label features**: coded_varname 953, abbreviation 468, visit_code_in_label 407, composite 264, count_field 28, date_field 7, time_field 4, lang_dutch 1

## drug_use_status (1188)

- **ctx_classes**: - 959, clinical_concept 118, sequence 64, anatomy_side 28, severity_type 15, method_source 4
- **category_type**: binary_yes_no 1044, - 101, nominal_few 25, frequency_likert 8, nominal_many 5, checkbox_yes 3
- **coding_style**: numeric_0_or_1_based 508, numeric_offset 446, - 101, text_codes 75, other_codes 28, non_english_codes 20
- **unit_class**: - 1180, duration 4, other_unit 3, concentration 1
- **visit_style**: visit_k_over_months 603, baseline_word 250, follow_up_n 92, visit_date 70, other_visit 57, month_n 55
- **label features**: coded_varname 940, visit_code_in_label 658, abbreviation 345, composite 41, score_scale 21, identifier 14, history_of 12, time_field 8

## drug_dose_regimen (935)

- **ctx_classes**: dose 432, dose|sequence|time_of_day 219, dose|time_of_day 183, dose|sequence 62, - 15, dose|statistic 10
- **category_type**: - 838, nominal_many 67, nominal_few 12, binary_yes_no 11, frequency_likert 7
- **coding_style**: - 838, numeric_0_or_1_based 78, other_codes 12, text_codes 6, numeric_offset 1
- **unit_class**: dose_mass 623, - 231, percent 65, other_unit 16
- **visit_style**: follow_up_n 453, baseline_word 164, visit_k_over_months 141, month_n 103, visit_date 60, other_visit 11
- **label features**: coded_varname 817, dose_timing 671, visit_code_in_label 244, abbreviation 172, question_text 23, count_field 10, history_of 6, composite 1

## imaging_ecg_measurement (698)

- **ctx_classes**: method_source 343, - 190, clinical_concept|method_source 119, clinical_concept 22, method_source|statistic 9, anatomy_side|method_source 9
- **category_type**: - 378, binary_yes_no 229, nominal_few 32, nominal_many 30, severity 27, yes_no_plus_unknown 2
- **coding_style**: - 378, numeric_0_or_1_based 286, numeric_offset 14, other_codes 13, text_codes 6, true_false 1
- **unit_class**: - 417, length_area_volume 114, duration 70, rate 26, percent 21, pressure 18
- **visit_style**: month_n 283, baseline_word 210, visit_k_over_months 86, visit_date 49, follow_up_n 49, study_day 12
- **label features**: coded_varname 494, visit_code_in_label 382, abbreviation 302, composite 79, time_field 22, duration_field 14, count_field 12, date_field 7

## event_outcome_followup (570)

- **ctx_classes**: clinical_concept|temporal 91, event_outcome 76, clinical_concept 68, - 51, clinical_concept|severity_type|statistic 46, event_outcome|temporal 38
- **category_type**: - 334, binary_yes_no 83, nominal_few 70, checkbox_yes 40, severity 30, yes_no_plus_unknown 6
- **coding_style**: - 334, numeric_0_or_1_based 206, text_codes 9, other_codes 8, true_false 8, numeric_offset 4
- **unit_class**: - 473, duration 92, date_format 5
- **visit_style**: end_of_study 152, visit_date 146, follow_up_n 63, visit_k_over_months 62, baseline_word 44, event_date 34
- **label features**: coded_varname 360, abbreviation 180, visit_code_in_label 82, count_field 69, date_field 65, question_text 65, since_last_visit 64, time_since 54

## condition_presence_history (479)

- **ctx_classes**: - 376, clinical_concept 58, method_source 39, sequence 4, anatomy_side 1, clinical_concept|method_source 1
- **category_type**: binary_yes_no 376, nominal_few 45, - 26, yes_no_plus_unknown 20, nominal_many 6, checkbox_yes 3
- **coding_style**: numeric_0_or_1_based 283, text_codes 66, other_codes 30, - 26, true_false 26, numeric_offset 25
- **unit_class**: - 474, duration 4, length_area_volume 1
- **visit_style**: baseline_word 287, visit_date 91, follow_up_n 37, other_visit 30, month_n 21, visit_k 7
- **label features**: coded_varname 233, composite 113, history_of 109, abbreviation 88, question_text 32, visit_code_in_label 28, score_scale 12, count_field 4

## unit_choice_or_other_unit (435)

- **ctx_classes**: unit_meta 285, severity_type|unit_meta 74, dose|unit_meta 35, dose|time_of_day|unit_meta 12, - 12, clinical_concept|unit_meta 6
- **category_type**: - 217, binary_yes_no 124, unit_choice 81, nominal_few 13
- **coding_style**: - 217, numeric_0_or_1_based 107, numeric_offset 97, text_codes 8, other_codes 6
- **unit_class**: - 395, dose_mass 40
- **visit_style**: visit_k_over_months 179, follow_up_n 168, baseline_word 56, other_visit 14, event_date 11, study_day 4
- **label features**: coded_varname 405, visit_code_in_label 179, other_unit 168, abbreviation 124, dose_timing 42, history_of 3, composite 2, question_text 1

## questionnaire_item (379)

- **ctx_classes**: - 356, method_source 11, clinical_concept 5, statistic 4, temporal 2, clinical_concept|method_source 1
- **category_type**: agreement_likert 208, nominal_few 56, status_never_former_current 49, frequency_likert 20, binary_yes_no 18, - 15
- **coding_style**: numeric_0_or_1_based 346, - 15, text_codes 8, true_false 5, other_codes 4, non_english_codes 1
- **unit_class**: - 368, other_unit 3, rate 2, pressure 2, length_area_volume 2, percent 1
- **visit_style**: follow_up_n 255, baseline_word 81, month_n 22, visit_k_over_months 12, other_visit 8, visit_date 1
- **label features**: coded_varname 364, question_text 305, composite 149, abbreviation 71, history_of 55, score_scale 54, visit_code_in_label 34, count_field 6

## vital_anthropometric (332)

- **ctx_classes**: - 320, clinical_concept 12
- **category_type**: - 320, nominal_few 6, binary_yes_no 5, checkbox_yes 1
- **coding_style**: - 320, numeric_0_or_1_based 10, non_english_codes 1, labels_only 1
- **unit_class**: pressure 118, rate 87, body_mass 63, length_area_volume 50, - 12, other_unit 2
- **visit_style**: baseline_word 101, visit_k_over_months 53, month_n 50, visit_k 47, follow_up_n 38, visit_date 29
- **label features**: coded_varname 244, visit_code_in_label 103, abbreviation 70, time_field 4, composite 2

## clinical_sign_symptom (318)

- **ctx_classes**: - 254, clinical_concept 45, method_source 8, dose 5, sequence 5, anatomy_side|clinical_concept 1
- **category_type**: binary_yes_no 265, severity 41, yes_no_plus_unknown 8, checkbox_yes 4
- **coding_style**: numeric_0_or_1_based 254, text_codes 20, numeric_offset 19, true_false 10, non_english_codes 7, other_codes 6
- **unit_class**: - 317, length_area_volume 1
- **visit_style**: baseline_word 97, month_n 60, visit_k_over_months 59, follow_up_n 46, visit_date 21, event_date 16
- **label features**: coded_varname 219, visit_code_in_label 120, abbreviation 68, composite 24, history_of 14, identifier 1

## lifestyle (317)

- **ctx_classes**: - 255, clinical_concept 43, method_source 10, clinical_concept|statistic 7, temporal 1, clinical_concept|temporal 1
- **category_type**: status_never_former_current 128, frequency_likert 93, binary_yes_no 38, - 33, nominal_few 7, agreement_likert 7
- **coding_style**: numeric_offset 169, numeric_0_or_1_based 103, - 33, text_codes 8, other_codes 2, non_english_codes 1
- **unit_class**: - 286, other_unit 23, duration 4, length_area_volume 3, rate 1
- **visit_style**: visit_k_over_months 183, baseline_word 69, follow_up_n 25, visit_k 21, month_n 7, visit_date 6
- **label features**: coded_varname 275, visit_code_in_label 190, abbreviation 98, question_text 35, composite 22, count_field 18, history_of 7, score_scale 2

## measurement_other (235)

- **ctx_classes**: - 135, clinical_concept 75, statistic 7, sequence 6, dose|sequence|time_of_day 5, severity_type 4
- **category_type**: - 161, nominal_few 45, nominal_many 17, status_never_former_current 12
- **coding_style**: - 161, numeric_offset 40, numeric_0_or_1_based 25, other_codes 9
- **unit_class**: - 165, length_area_volume 30, duration 23, other_unit 12, dose_mass 5
- **visit_style**: baseline_word 56, other_visit 38, visit_k_over_months 38, visit_date 35, study_day 27, follow_up_n 26
- **label features**: coded_varname 149, abbreviation 70, visit_code_in_label 51, composite 25, time_field 12, date_field 6, age_field 5, identifier 5

## date_time_field (211)

- **ctx_classes**: - 108, temporal 90, clinical_concept 10, sequence 1, clinical_concept|temporal 1, temporal|unit_meta 1
- **category_type**: - 199, nominal_few 10, binary_yes_no 2
- **coding_style**: - 199, numeric_0_or_1_based 11, other_codes 1
- **unit_class**: - 123, date_format 67, duration 16, other_unit 5
- **visit_style**: baseline_word 60, visit_date 46, visit_k_over_months 43, follow_up_n 28, other_visit 22, month_n 6
- **label features**: date_field 176, coded_varname 139, abbreviation 48, visit_code_in_label 34, time_field 20, composite 10, time_since 9, question_text 8

## observation_other (148)

- **ctx_classes**: - 91, clinical_concept 23, severity_type 21, method_source 2, clinical_concept|severity_type 2, temporal 2
- **category_type**: - 63, nominal_many 40, nominal_few 26, status_never_former_current 19
- **coding_style**: numeric_0_or_1_based 64, - 63, numeric_offset 15, other_codes 6
- **unit_class**: - 138, duration 6, rate 2, length_area_volume 1, body_mass 1
- **visit_style**: follow_up_n 45, visit_k_over_months 35, baseline_word 32, study_day 12, visit_date 5, event_date 5
- **label features**: coded_varname 107, abbreviation 34, visit_code_in_label 34, free_text 10, composite 7, age_field 3, count_field 2

## score_scale_classification (130)

- **ctx_classes**: - 104, clinical_concept 18, method_source 5, temporal 2, severity_type 1
- **category_type**: - 80, class_grade 33, nominal_few 12, nominal_many 3, checkbox_yes 1, binary_yes_no 1
- **coding_style**: - 80, numeric_0_or_1_based 23, other_codes 23, text_codes 4
- **unit_class**: - 110, body_mass 11, other_unit 9
- **visit_style**: baseline_word 43, visit_date 41, visit_k_over_months 16, follow_up_n 12, month_n 8, visit_k 6
- **label features**: score_scale 123, coded_varname 73, abbreviation 70, visit_code_in_label 21, composite 13, date_field 3, count_field 2

## family_history (110)

- **ctx_classes**: - 30, family 29, family|temporal 27, temporal 11, clinical_concept|temporal 7, clinical_concept|reason_cause|temporal 6
- **category_type**: - 50, yes_no_plus_unknown 36, binary_yes_no 13, agreement_likert 9, nominal_few 2
- **coding_style**: - 50, numeric_0_or_1_based 48, text_codes 9, other_codes 3
- **unit_class**: - 73, duration 37
- **visit_style**: baseline_word 79, follow_up_n 19, visit_date 12
- **label features**: family_history 110, coded_varname 99, history_of 87, age_field 41, question_text 24, abbreviation 15, composite 13, count_field 12

## reference_range (108)

- **ctx_classes**: reference_range 102, clinical_concept 5, unit_meta 1
- **category_type**: - 107, nominal_few 1
- **coding_style**: - 107, other_codes 1
- **unit_class**: concentration 60, - 48
- **visit_style**: visit_k_over_months 54, follow_up_n 37, baseline_word 12, study_day 5
- **label features**: reference_range 107, abbreviation 103, coded_varname 97, composite 60, visit_code_in_label 54, other_unit 2

## demographics (100)

- **ctx_classes**: - 93, clinical_concept 5, temporal 1, method_source 1
- **category_type**: - 56, sex 26, nominal_few 6, nominal_many 5, binary_yes_no 5, frequency_likert 2
- **coding_style**: - 56, numeric_0_or_1_based 26, other_codes 15, text_codes 2, labels_only 1
- **unit_class**: - 76, duration 15, concentration 9
- **visit_style**: baseline_word 59, visit_date 16, study_day 13, month_n 7, other_visit 4, visit_k 1
- **label features**: coded_varname 33, age_field 18, abbreviation 16, composite 13, score_scale 5, visit_code_in_label 5, question_text 2

## admin_identifier (99)

- **ctx_classes**: - 75, clinical_concept 8, method_source 8, clinical_concept|temporal 3, clinical_concept|sequence 2, sequence 1
- **category_type**: - 73, nominal_few 12, binary_yes_no 7, checkbox_yes 3, yes_no_plus_unknown 2, nominal_many 1
- **coding_style**: - 73, numeric_0_or_1_based 16, other_codes 6, labels_only 2, numeric_offset 1, text_codes 1
- **unit_class**: - 94, duration 2, date_format 1, other_unit 1, concentration 1
- **visit_style**: study_day 33, baseline_word 31, follow_up_n 12, visit_k 7, visit_date 5, other_visit 4
- **label features**: identifier 55, coded_varname 38, abbreviation 23, date_field 13, visit_code_in_label 9, score_scale 5, question_text 4, dose_timing 4

## visit_period (72)

- **ctx_classes**: temporal 30, - 21, clinical_concept 17, method_source 4
- **category_type**: - 37, binary_yes_no 13, nominal_many 13, nominal_few 9
- **coding_style**: - 37, numeric_0_or_1_based 15, numeric_offset 13, other_codes 7
- **unit_class**: - 69, duration 3
- **visit_style**: visit_k_over_months 52, baseline_word 8, follow_up_n 5, study_day 3, other_visit 2, visit_date 1
- **label features**: coded_varname 64, abbreviation 32, visit_code_in_label 28, duration_field 1

## death_cause (63)

- **ctx_classes**: clinical_concept 48, - 7, severity_type 3, anatomy_side 2, event_outcome 2, temporal 1
- **category_type**: nominal_many 35, binary_yes_no 19, - 6, nominal_few 2, frequency_likert 1
- **coding_style**: numeric_0_or_1_based 55, - 6, non_english_codes 1, numeric_offset 1
- **unit_class**: - 63
- **visit_style**: baseline_word 36, event_date 14, other_visit 5, visit_k_over_months 3, end_of_study 3, visit_date 1
- **label features**: coded_varname 47, abbreviation 10, composite 5, question_text 1, event_prefix 1, score_scale 1

## condition_onset_age_date (43)

- **ctx_classes**: temporal 42, clinical_concept|temporal 1
- **category_type**: - 41, nominal_few 2
- **coding_style**: - 41, numeric_0_or_1_based 1, other_codes 1
- **unit_class**: duration 36, - 7
- **visit_style**: baseline_word 39, visit_date 3, other_visit 1
- **label features**: coded_varname 19, age_field 11, abbreviation 9, history_of 8, duration_field 2, score_scale 2

## procedure_device (40)

- **ctx_classes**: - 25, clinical_concept 11, temporal 3, statistic 1
- **category_type**: binary_yes_no 30, nominal_few 6, nominal_many 2, - 2
- **coding_style**: numeric_0_or_1_based 20, non_english_codes 13, text_codes 2, other_codes 2, - 2, numeric_offset 1
- **unit_class**: - 39, duration 1
- **visit_style**: baseline_word 32, other_visit 6, visit_date 1, end_of_study 1
- **label features**: coded_varname 27, abbreviation 15, composite 7, history_of 2

## functional_test (37)

- **ctx_classes**: - 19, clinical_concept 10, sequence 6, statistic 2
- **category_type**: - 25, binary_yes_no 10, nominal_few 2
- **coding_style**: - 25, numeric_0_or_1_based 6, text_codes 3, other_codes 2, true_false 1
- **unit_class**: - 19, body_mass 10, length_area_volume 7, percent 1
- **visit_style**: baseline_word 19, visit_date 8, month_n 6, follow_up_n 4
- **label features**: coded_varname 32, abbreviation 7, visit_code_in_label 6, composite 3, date_field 2, free_text 1

## drug_change_reason (32)

- **ctx_classes**: event_outcome 32
- **category_type**: nominal_few 20, - 10, binary_yes_no 2
- **coding_style**: numeric_0_or_1_based 22, - 10
- **unit_class**: - 22, duration 10
- **visit_style**: visit_k_over_months 32
- **label features**: abbreviation 32, coded_varname 32, visit_code_in_label 32

## adherence (24)

- **ctx_classes**: - 18, clinical_concept 6
- **category_type**: binary_yes_no 11, nominal_few 8, nominal_many 5
- **coding_style**: numeric_0_or_1_based 23, numeric_offset 1
- **unit_class**: - 24
- **visit_style**: month_n 20, visit_k_over_months 3, event_date 1
- **label features**: coded_varname 23, visit_code_in_label 23, abbreviation 4

## condition_type_severity (20)

- **ctx_classes**: - 13, severity_type 6, clinical_concept 1
- **category_type**: class_grade 11, nominal_few 4, severity 3, - 1, nominal_many 1
- **coding_style**: numeric_0_or_1_based 11, other_codes 8, - 1
- **unit_class**: - 20
- **visit_style**: baseline_word 8, month_n 5, visit_date 4, follow_up_n 1, visit_k_over_months 1, event_date 1
- **label features**: score_scale 12, abbreviation 11, coded_varname 10, visit_code_in_label 6, history_of 4, composite 2, question_text 1

## drug_dates_duration (12)

- **ctx_classes**: - 7, temporal 4, event_outcome|temporal 1
- **category_type**: - 10, binary_yes_no 2
- **coding_style**: - 10, numeric_0_or_1_based 2
- **unit_class**: - 9, duration 2, date_format 1
- **visit_style**: study_day 7, visit_date 3, visit_k_over_months 2
- **label features**: time_field 8, composite 7, date_field 7, abbreviation 5, coded_varname 3, visit_code_in_label 2, age_field 1, time_since 1

## Sub-patterns across all rows

- **ctx_classes**: - 4688, clinical_concept 1087, dose 976, method_source 576, temporal 485, unit_meta 424, time_of_day 420, sequence 399, severity_type 190, event_outcome 172, statistic 135, reason_cause 106, reference_range 102, anatomy_side 61, family 56
- **category_type**: - 4368, binary_yes_no 2324, nominal_few 444, nominal_many 242, agreement_likert 227, status_never_former_current 212, frequency_likert 131, severity 108, unit_choice 81, yes_no_plus_unknown 80, checkbox_yes 55, class_grade 50, sex 26
- **coding_style**: - 4368, numeric_0_or_1_based 2570, numeric_offset 847, text_codes 231, other_codes 195, non_english_codes 68, true_false 61, labels_only 8
- **unit_class**: - 5392, concentration 975, dose_mass 669, duration 327, length_area_volume 231, percent 217, pressure 138, other_unit 122, rate 118, body_mass 85, date_format 74
- **visit_style**: baseline_word 2213, visit_k_over_months 1918, follow_up_n 1514, month_n 844, visit_date 826, other_visit 277, visit_k 276, study_day 205, end_of_study 165, event_date 99, - 11
- **label features**: coded_varname 6296, visit_code_in_label 2732, abbreviation 2490, composite 916, dose_timing 728, question_text 506, history_of 329, date_field 289, score_scale 240, count_field 170, other_unit 170, family_history 110, time_field 108, reference_range 107, age_field 82, identifier 78, since_last_visit 76, duration_field 68, time_since 66, event_prefix 40
