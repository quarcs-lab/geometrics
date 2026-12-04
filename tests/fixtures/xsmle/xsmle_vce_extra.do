* xsmle_vce_extra.do: converged individual-effects targets for the robust variances.
*
* The two-way runs of xsmle_parity.do do not converge in xsmle 1.4.5, so the
* Driscoll-Kraay and clustered variances are pinned here on unit-effects fits.
* Run from other/ (after xsmle_parity.do, which creates xsmle_parity_out/):
*   stata-se -b do ../tests/fixtures/xsmle/xsmle_vce_extra.do
* Writes xsmle_parity_out/vce_extra.csv (run, eq, term, b, se) and
* xsmle_parity_out/vce_extra_scalars.csv (run, name, value).
version 15
clear all
set more off
local CIG "https://raw.githubusercontent.com/quarcs-lab/data-open/4636fe2be9a9048c8ffcf306562baf29692f2e31/cigar"
use "`CIG'/Wct_bin.dta", clear
spmat dta Wst m1-m46, norm(row) replace
use "`CIG'/baltagi_cigar.dta", clear
xtset state year

file open est using "xsmle_parity_out/vce_extra.csv", write replace
file write est "run,eq,term,b,se" _n
file open sca using "xsmle_parity_out/vce_extra_scalars.csv", write replace
file write sca "run,name,value" _n

capture program drop dump
program define dump
    args run
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    local cn : colfullnames `b'
    local k = colsof(`b')
    forvalues j = 1/`k' {
        local nm : word `j' of `cn'
        gettoken eq term : nm, parse(":")
        local term = subinstr("`term'", ":", "", 1)
        file write est "`run',`eq',`term'," %21.15g (`b'[1,`j']) "," %21.15g (sqrt(`V'[`j',`j'])) _n
    }
    foreach s in ll converged N {
        file write sca "`run',`s'," %21.15g (e(`s')) _n
    }
end

quietly xsmle logc logp logy, fe type(ind) wmat(Wst) model(sar) vce(dkraay) nolog
dump vce_sar_ind_dkraay
quietly xsmle logc logp logy, fe type(ind) wmat(Wst) model(sdm) vce(dkraay 2) nolog
dump vce_sdm_ind_dkraay2
quietly xsmle logc logp logy, fe type(ind) emat(Wst) model(sem) vce(dkraay) nolog
dump vce_sem_ind_dkraay
quietly xsmle logc logp logy, fe type(ind) wmat(Wst) model(sdm) vce(robust) nolog
dump vce_sdm_ind_cluster
quietly xsmle logc logp logy, fe type(ind) wmat(Wst) emat(Wst) model(sac) vce(robust) nolog
dump vce_sac_ind_cluster
quietly xsmle logc logp logy, fe type(ind) wmat(Wst) model(sdm) dlag(1) vce(robust) nolog
dump vce_sdm_ind_dlag1_cluster
quietly xsmle logc logp logy, fe type(ind) wmat(Wst) model(sar) dlag(3) vce(dkraay) nolog
dump vce_sar_ind_dlag3_dkraay

file close est
file close sca
