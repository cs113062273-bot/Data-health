p='src/best/merge_v2.py'; s=open(p,encoding='utf-8').read()
i=s.index("    # LR-vs-LT with my cuts"); j=s.index("    x = G.pick(d2).reset_index(drop=True)")
new='''    # LR-vs-LT with my cuts: out-of-fold score for resection patients in c, full-fit score for everybody else
    lr = P2.prep(pd.read_csv(HLT / "data_clean" / "lr_clean_v2.csv"))
    lr = lr[(lr.dup == 0) & lr.os_month.notna() & lr.death.notna() & lr.milan_in.notna()].reset_index(drop=True)
    lt = pd.read_csv(HLT / "data_clean" / "lt_clean_v2.csv")
    lt["cp_ge6"] = (lt.child_pugh >= 6).astype(float).where(lt.child_pugh.notna())
    lt["multi_tumor"] = (lt.n_tumor >= 2).astype(float).where(lt.n_tumor.notna())
    lt = lt[(lt.salvage_lt == 0) & lt.os_month.notna() & lt.death.notna() & lt.milan_in.notna()].reset_index(drop=True)
    lr, lt = lr[lr.op_year.notna()].reset_index(drop=True), lt[lt.op_year.notna()].reset_index(drop=True)
    assert (d.trt == 0).sum() == len(lr) and (d.trt == 1).sum() == len(lt)
    dummy = dict(ntr_event=0, ntr_time=1)
    full_lr = pd.Series(coxnet_lp(c, lr.assign(**dummy), V.FT), index=lr.index)
    oof = lr.lr_row.map(pd.Series(mine_ft, index=c.lr_row))
    d2 = d.copy()
    d2["risk"] = np.nan
    d2.loc[d2.trt == 0, "risk"] = oof.fillna(full_lr).values
    d2.loc[d2.trt == 1, "risk"] = coxnet_lp(c, lt.assign(**dummy), V.FT)
'''
s=s[:i]+new+s[j:]
open(p,'w',encoding='utf-8').write(s)
