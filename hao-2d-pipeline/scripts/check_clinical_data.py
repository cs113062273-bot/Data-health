"""Clinical-data template + feasibility checker for proposal tasks P1-P4.

  python scripts/check_clinical_data.py --write-template          # writes the empty template + data dictionary
  python scripts/check_clinical_data.py --check filled.csv        # validates a filled sheet, reports P1-P4 feasibility

The checker never fits a model. It verifies types, date order and pre-operative
timing, links patient codes to the existing image groups, derives ALBI / MELD
when their components exist, and counts eligible patients and events per task
(events-per-variable guidance from proposal Sec. 3.6/3.7). Output is a JSON report.
"""
from __future__ import annotations
import argparse, csv, json, math, re
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/proposal_aligned_v1'

# name, type, unit/allowed, timing, used by, description (zh)
FIELDS = [
    ('patient_code', 'id', '01-217，與影像檔名前綴相同', 'n/a', 'all', '去識別化病人編號；必須能對到影像檔名（例如 03-5.pdf → 03）'),
    ('treatment', 'cat', 'LR / LT', 'n/a', 'all', '實際接受的手術：LR 肝切除、LT 肝臟移植'),
    ('surgery_date', 'date', 'YYYY-MM-DD', 'n/a', 'all', '手術日期（P1-P4 的時間零點）'),
    ('ct_date', 'date', 'YYYY-MM-DD', 'pre-op', 'imaging', '本研究使用之術前 CT 日期；需早於手術'),
    ('ct_phases_available', 'text', '例：arterial;portal;delayed', 'pre-op', 'imaging', '可取得的顯影期相'),
    ('dicom_available', 'bool', '1 / 0', 'n/a', 'imaging', '是否能提供 DICOM（3D radiomics、5 mm ring、SMI 必要）'),
    ('l3_in_scan', 'bool', '1 / 0', 'n/a', 'SMI', 'CT 是否涵蓋第三腰椎 L3'),
    ('age_years', 'num', 'years', 'pre-op', 'all', '手術時年齡'),
    ('sex', 'cat', 'M / F', 'n/a', 'all', '性別'),
    ('height_cm', 'num', 'cm', 'pre-op', 'SMI', '身高（SMI = 肌肉面積 / 身高²）'),
    ('weight_kg', 'num', 'kg', 'pre-op', 'all', '體重'),
    ('hbv', 'bool', '1 / 0', 'pre-op', 'all', 'B 型肝炎'),
    ('hcv', 'bool', '1 / 0', 'pre-op', 'all', 'C 型肝炎'),
    ('alcohol', 'bool', '1 / 0', 'pre-op', 'all', '酒精性肝病'),
    ('cirrhosis', 'bool', '1 / 0', 'pre-op', 'all', '肝硬化'),
    ('child_pugh_class', 'cat', 'A / B / C', 'pre-op', 'all', 'Child-Pugh 分級'),
    ('lab_date', 'date', 'YYYY-MM-DD', 'pre-op', 'all', '以下檢驗的採檢日期；需早於手術'),
    ('afp_ng_ml', 'num', 'ng/mL', 'pre-op', 'all', '甲型胎兒蛋白 AFP'),
    ('albumin_g_dl', 'num', 'g/dL', 'pre-op', 'all', '白蛋白（算 ALBI）'),
    ('bilirubin_mg_dl', 'num', 'mg/dL', 'pre-op', 'all', '總膽紅素（算 ALBI、MELD）'),
    ('inr', 'num', 'ratio', 'pre-op', 'all', 'INR（算 MELD）'),
    ('creatinine_mg_dl', 'num', 'mg/dL', 'pre-op', 'all', '肌酸酐（算 MELD）'),
    ('platelet_10e3_ul', 'num', '10^3/uL', 'pre-op', 'all', '血小板'),
    ('albi_score', 'num', 'score', 'pre-op', 'all', 'ALBI；可留空，由程式由白蛋白與膽紅素計算'),
    ('meld_score', 'num', 'score', 'pre-op', 'all', 'MELD；可留空，由程式計算'),
    ('tumor_number', 'int', 'count', 'pre-op', 'all', '術前影像判讀之腫瘤數'),
    ('max_tumor_diameter_cm', 'num', 'cm', 'pre-op', 'all', '最大腫瘤直徑'),
    ('macrovascular_invasion', 'bool', '1 / 0', 'pre-op', 'all', '影像上大血管侵犯'),
    ('within_milan_preop', 'bool', '1 / 0', 'pre-op', 'all', '術前是否符合 Milan criteria'),
    ('bclc_stage', 'cat', '0 / A / B / C / D', 'pre-op', 'all', 'BCLC 分期'),
    ('recurrence', 'bool', '1 / 0', 'outcome', 'P1,P2,P3', '追蹤期間是否復發（LR：肝切除後；LT：移植後）'),
    ('recurrence_date', 'date', 'YYYY-MM-DD', 'outcome', 'P1,P2,P3', '首次復發日期；未復發留空'),
    ('recurrence_within_milan', 'bool', '1 / 0', 'outcome', 'P2', '復發時是否仍符合 Milan（0 = 不可移植性復發 NTR）'),
    ('last_followup_date', 'date', 'YYYY-MM-DD', 'outcome', 'P1,P2,P3', '最後追蹤日期（未發生事件者的設限時間）'),
    ('death', 'bool', '1 / 0', 'outcome', 'P1,P2,P3', '追蹤期間死亡（競爭風險 / 存活分析）'),
    ('death_date', 'date', 'YYYY-MM-DD', 'outcome', 'P1,P2,P3', '死亡日期'),
    ('phlf_isgls_grade', 'cat', 'none / A / B / C', 'outcome', 'P4', '肝切除後肝衰竭 ISGLS 分級（術後第 5 天以後評估）'),
]
TASKS = {
    'P1_LR_recurrence_RFS': dict(treatment='LR', needs=['surgery_date', 'recurrence', 'last_followup_date'], event='recurrence'),
    'P2_LR_non_transplantable_recurrence': dict(treatment='LR', needs=['surgery_date', 'recurrence', 'recurrence_within_milan', 'last_followup_date'], event='ntr'),
    'P3_LT_post_transplant_recurrence': dict(treatment='LT', needs=['surgery_date', 'recurrence', 'last_followup_date'], event='recurrence'),
    'P4_LR_PHLF_gradeB_C': dict(treatment='LR', needs=['phlf_isgls_grade'], event='phlf_bc'),
}
ALLOWED = {'treatment': {'LR', 'LT'}, 'sex': {'M', 'F'}, 'child_pugh_class': {'A', 'B', 'C'},
           'bclc_stage': {'0', 'A', 'B', 'C', 'D'}, 'phlf_isgls_grade': {'none', 'A', 'B', 'C'}}


def write_template():
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / 'clinical_data_template.csv', 'w', newline='', encoding='utf-8-sig') as f:
        csv.writer(f).writerow([x[0] for x in FIELDS])
    with open(OUT / 'clinical_data_dictionary.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f); w.writerow(['欄位', '型別', '單位或允許值', '時間點', '用於', '說明'])
        w.writerows(FIELDS)
    print('wrote', OUT / 'clinical_data_template.csv', OUT / 'clinical_data_dictionary.csv')


def parse_date(s):
    return date.fromisoformat(s) if s else None


def image_groups():
    groups = set()
    for p in (ROOT / '去識別化影像').iterdir():
        mt = re.match(r'(\d+)-', p.name)
        if mt:
            groups.add(int(mt.group(1)))
    return groups


def albi(alb_g_dl, bili_mg_dl):
    return math.log10(bili_mg_dl * 17.1) * 0.66 - 0.085 * (alb_g_dl * 10)


def meld(bili, inr, cr):
    b, i, c = max(bili, 1.), max(inr, 1.), min(max(cr, 1.), 4.)
    return 3.78 * math.log(b) + 11.2 * math.log(i) + 9.57 * math.log(c) + 6.43


def check(path):
    rows = list(csv.DictReader(open(path, encoding='utf-8-sig')))
    types = {f[0]: f[1] for f in FIELDS}
    errors, warnings = [], []
    missing_cols = [f[0] for f in FIELDS if rows and f[0] not in rows[0]]
    if missing_cols:
        errors.append(f'missing columns: {missing_cols}')
    groups = image_groups(); seen = set(); clean = []
    for n, r in enumerate(rows, start=2):
        pid = (r.get('patient_code') or '').strip()
        tag = f'row {n} (patient {pid})'
        try:
            code = int(pid)
        except ValueError:
            errors.append(f'{tag}: patient_code not an integer'); continue
        if code in seen:
            errors.append(f'{tag}: duplicate patient_code')
        seen.add(code)
        if code not in groups:
            warnings.append(f'{tag}: no image group {code:02d}-* in 去識別化影像')
        v = {}
        for k, t in types.items():
            s = (r.get(k) or '').strip()
            if not s:
                v[k] = None; continue
            try:
                v[k] = (parse_date(s) if t == 'date' else float(s) if t == 'num' else int(s) if t in ('int', 'bool') else s)
                if t == 'bool' and v[k] not in (0, 1):
                    raise ValueError
                if k in ALLOWED and s not in ALLOWED[k]:
                    raise ValueError
            except ValueError:
                errors.append(f'{tag}: {k}={s!r} not valid {t}'); v[k] = None
        for a, b in [('ct_date', 'surgery_date'), ('lab_date', 'surgery_date')]:
            if v.get(a) and v.get('surgery_date') and v[a] > v['surgery_date']:
                errors.append(f'{tag}: {a} after surgery_date -> not pre-operative (proposal 3.2.2)')
        for a in ['recurrence_date', 'last_followup_date', 'death_date']:
            if v.get(a) and v.get('surgery_date') and v[a] < v['surgery_date']:
                errors.append(f'{tag}: {a} before surgery_date')
        if v.get('recurrence') == 1 and not v.get('recurrence_date'):
            errors.append(f'{tag}: recurrence=1 without recurrence_date')
        if v.get('recurrence') == 1 and v.get('treatment') == 'LR' and v.get('recurrence_within_milan') is None:
            warnings.append(f'{tag}: recurrence_within_milan missing -> NTR label undefined for P2')
        if v.get('albi_score') is None and v.get('albumin_g_dl') and v.get('bilirubin_mg_dl'):
            v['albi_score'] = albi(v['albumin_g_dl'], v['bilirubin_mg_dl'])
        if v.get('meld_score') is None and all(v.get(k) for k in ['bilirubin_mg_dl', 'inr', 'creatinine_mg_dl']):
            v['meld_score'] = meld(v['bilirubin_mg_dl'], v['inr'], v['creatinine_mg_dl'])
        v['ntr'] = 1 if v.get('recurrence') == 1 and v.get('recurrence_within_milan') == 0 else (0 if v.get('recurrence') is not None else None)
        v['phlf_bc'] = 1 if v.get('phlf_isgls_grade') in ('B', 'C') else (0 if v.get('phlf_isgls_grade') else None)
        clean.append(v)
    tasks = {}
    for name, spec in TASKS.items():
        cohort = [v for v in clean if v.get('treatment') == spec['treatment']]
        eligible = [v for v in cohort if all(v.get(k) is not None for k in spec['needs'])]
        events = sum(1 for v in eligible if v.get(spec['event']) == 1)
        tasks[name] = dict(cohort=len(cohort), eligible=len(eligible), events=events,
                           max_predictors_at_10_events_per_variable=events // 10,
                           feasible=('yes' if events >= 50 else 'limited: few predictors, cross-validation only' if events >= 20
                                     else 'not feasible for a predictive model (<20 events); descriptive analysis only'))
    smi = sum(1 for v in clean if v.get('dicom_available') == 1 and v.get('l3_in_scan') == 1 and v.get('height_cm'))
    report = dict(file=str(path), rows=len(rows), errors=errors, warnings=warnings,
                  patients_linked_to_images=sum(1 for v in clean if int(v['patient_code']) in groups),
                  dicom_available=sum(1 for v in clean if v.get('dicom_available') == 1),
                  smi_computable=smi, albi_available=sum(1 for v in clean if v.get('albi_score') is not None),
                  meld_available=sum(1 for v in clean if v.get('meld_score') is not None), tasks=tasks,
                  note='Feasibility thresholds are rules of thumb (about 10 events per candidate predictor). Fitting P1-P4 models is a separate step.')
    out = Path(path).with_suffix('.check.json')
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=1, default=str))
    return report


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--write-template', action='store_true')
    ap.add_argument('--check')
    a = ap.parse_args()
    if a.write_template:
        write_template()
    if a.check:
        check(a.check)
