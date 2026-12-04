*! xsmle_parity.do -- parity targets for geometrics.analyze_spatial_panel_model()
*
* Generates genuine xsmle estimates (and the exact data they were computed on)
* so the Python port can be tested against Stata at full precision.
*
* HOW TO RUN
*   1. Requirements: xsmle (ssc install xsmle) and spmat from sppack
*      (net install st0292, from(http://www.stata-journal.com/software/sj13-2)).
*   2. cd to the folder holding the Stata Journal st0470 replication files
*      (state_power_demand.dta, state_spatial_dbf.dta, wstate_rook.spmat,
*      asl_contiguity_mat_ns.dta; plus workshop/migr_unemp_long.dta and
*      workshop/W5bin.txt for section D) -- in the geometrics repo that is other/:
*          cd "<path>/geometrics/other"
*          do "../tests/fixtures/xsmle/xsmle_parity.do"
*   3. Internet access is needed once (the cigarette panel is read from
*      quarcs-lab/data-open pinned to commit 4636fe2).
*   4. Send back the whole folder other/xsmle_parity_out/ (CSV files + the log).
*
* OUTPUT (other/xsmle_parity_out/)
*   runs.csv               one row per estimation: name, rc (0 = ok), converged
*   <run>_b.csv            eq, term, b, se (all of e(b), incl. effects blocks)
*   <run>_V.csv            full labelled e(V)
*   <run>_scalars.csv      every e() scalar (N, ll, r2_*, converged, ...)
*   <run>_alpha.csv        predict a (individual fixed effects), type(ind) runs
*   <test>.csv             chi2, df, p of the Wald tests
*   *_data.csv, *_W*.csv   the exact panels and W matrices (edge lists)
*   xsmle_parity.log       full log incl. `which xsmle` and every e() listing
*
* Every estimation is wrapped in -capture noisily-: a failing specification is
* recorded in runs.csv with its return code and the do-file carries on.

clear all
set more off
set linesize 120

global OUT "xsmle_parity_out"
capture mkdir "$OUT"
capture log close _all
log using "$OUT/xsmle_parity.log", text replace name(gp)

display "Stata " c(stata_version) " (" c(flavor) "), rng = " c(rng_current) ", " c(current_date) " " c(current_time)
which xsmle
which spmat
foreach f in state_power_demand.dta state_spatial_dbf.dta wstate_rook.spmat asl_contiguity_mat_ns.dta {
    confirm file "`f'"
}

* ---------------------------------------------------------------------------
* Mata helpers (CSV export, spatial lags) + the paper's simulation functions
* ---------------------------------------------------------------------------
mata: mata set matastrict off
mata:

void _gp_write_lines(string scalar fn, string colvector lines)
{
    real scalar fh, i
    if (fileexists(fn)) unlink(fn)
    fh = fopen(fn, "w")
    for (i = 1; i <= rows(lines); i++) fput(fh, lines[i])
    fclose(fh)
}

string scalar _gp_num(real scalar x)
{
    if (missing(x)) return("")
    return(strtrim(strofreal(x, "%21.15g")))
}

void _gp_export_est(string scalar name, string scalar outdir)
{
    real rowvector b
    real matrix V
    string matrix cs
    string colvector lines
    string scalar row
    real scalar j, i, k, v
    b = st_matrix("e(b)")
    V = st_matrix("e(V)")
    cs = st_matrixcolstripe("e(b)")
    k = cols(b)
    lines = J(k + 1, 1, "")
    lines[1] = "eq,term,b,se"
    for (j = 1; j <= k; j++) {
        v = (rows(V) >= j ? V[j, j] : .)
        lines[j + 1] = cs[j, 1] + "," + cs[j, 2] + "," + _gp_num(b[j]) + "," + _gp_num(v >= 0 ? sqrt(v) : .)
    }
    _gp_write_lines(outdir + "/" + name + "_b.csv", lines)
    if (rows(V) != k) return
    lines = J(k + 1, 1, "")
    row = "eq,term"
    for (j = 1; j <= k; j++) row = row + "," + cs[j, 1] + ":" + cs[j, 2]
    lines[1] = row
    for (j = 1; j <= k; j++) {
        row = cs[j, 1] + "," + cs[j, 2]
        for (i = 1; i <= k; i++) row = row + "," + _gp_num(V[j, i])
        lines[j + 1] = row
    }
    _gp_write_lines(outdir + "/" + name + "_V.csv", lines)
}

// W as an edge list: row_id, col_id, weight (non-zero cells only)
void _gp_export_W(real matrix W, string scalar fn, real colvector ids)
{
    real scalar i, j, n
    string colvector lines
    n = rows(W)
    lines = "row_id,col_id,weight"
    for (i = 1; i <= n; i++) {
        for (j = 1; j <= n; j++) {
            if (W[i, j] != 0) {
                lines = lines \ (_gp_num(ids[i]) + "," + _gp_num(ids[j]) + "," + _gp_num(W[i, j]))
            }
        }
    }
    _gp_write_lines(fn, lines)
}

// newv = W * v period by period; data must be sorted by (time, unit) and balanced
void _gp_splag(string scalar v, string scalar newv, real matrix W)
{
    real colvector x, out
    real scalar n, T, t, a, z
    n = rows(W)
    x = st_data(., v)
    T = rows(x) / n
    if (T != trunc(T)) _error(3200, "panel is not balanced for W")
    out = J(rows(x), 1, .)
    for (t = 1; t <= T; t++) {
        a = (t - 1) * n + 1
        z = t * n
        out[a::z] = W * x[a::z]
    }
    (void) st_addvar("double", newv)
    st_store(., newv, out)
}

// ---- verbatim from the paper's sj_examples_simdata.do ----
real matrix sim_data_durbin(real scalar seed,
                            real scalar n,
                            real scalar T,
                            real scalar rho,
                            real vector beta,
                            real vector theta,
                            real scalar sigma_a,
                            real matrix W,
                            string scalar type,
                            real scalar tau)
{
real vector idcode,info,panels, year, i, upd_time, alpha, alpha_panels, u,y,N, unif_extr
real matrix X

N = n*T
rseed(seed)
idcode = rowsum((1::n)#I(T))
info = panelsetup(idcode,1,2)
panels = panelstats(info)[1]
year = (1::T)#J(1,n,1)
year = vec(year)
alpha = rowsum(rnormal(n,1,0,sigma_a)#I(T))
x1 = tau*alpha + sqrt(1-tau^2)*rnormal(N,1,0,1)
z = 0.5*x1 + sqrt(1-0.5^2)*rnormal(N,1,0,1)
x2 = tau*alpha + sqrt(1-tau^2)*rnormal(N,1,0,1)
x3 = tau*alpha + sqrt(1-tau^2)*rnormal(N,1,0,1)
x=(x1,x2,x3)
eps = rnormal(N,1,0,1)
inv_rho = luinv(I(n)-rho*W)
data=(idcode, year, alpha, x, eps, z)
data = sort(data,(2,1))
info_t = panelsetup(data[.,2],1,2)
y = J(0,1,.)
for (t=1; t<=T; t++) {
    wx_theta= (W * panelsubmatrix(data[.,4..6],t,info_t)) * theta'
    y = y \ (inv_rho * (panelsubmatrix(data[.,3],t,info_t) + panelsubmatrix(data[.,4..6],t,info_t) * beta' + wx_theta + panelsubmatrix(data[.,7],t,info_t)))
}
st_store(.,("id","t","y","x1","x2","x3","alpha","z"),
           (data[.,1],data[.,2],y,data[.,4],data[.,5],data[.,6],data[.,3],data[.,8]))

}

real matrix sim_data_sdm_yu_dejong_lee(real scalar seed,
                            real scalar n,
                            real scalar T,
                            real scalar rho,
                            real scalar tau,
                            real scalar lambda,
                            real vector beta,
                            real vector theta,
                            real scalar sigma_a,
                            real matrix W,
                            real scalar phi)
{
real vector idcode,info,panels, year, i, upd_time, alpha, alpha_panels, u,y,N, unif_extr
real matrix X

burnin = 20
T = T + burnin
N = n*T
rseed(seed)
idcode = rowsum((1::n)#I(T))
info = panelsetup(idcode,1,2)
panels = panelstats(info)[1]
year = (1::T)#J(1,n,1)
year = vec(year)

alpha = rowsum(rnormal(n,1,0,sigma_a)#I(T))
x1 = phi*alpha + sqrt(1-phi^2)*rnormal(N,1,0,1)
x2 = phi*alpha + sqrt(1-phi^2)*rnormal(N,1,0,1)
x3 = phi*alpha + sqrt(1-phi^2)*rnormal(N,1,0,1)

eps = rnormal(N,1,0,1)
inv_rho = luinv(I(n)-rho*W)

// Initial condition
init = rnormal(n,1,0,1)
yi0 = rowsum(init#I(T))
init_wyi0 = W*init
Wyi0 = rowsum(init_wyi0#I(T))

data=(idcode, year, yi0, alpha, x1, x2, x3, eps, Wyi0)
data = sort(data,(2,1))
info_t = panelsetup(data[.,2],1,1)

y = J(0,1,.)
Wy = J(0,1,.)
for (t=1; t<=T; t++) {
    wx_theta= (W * panelsubmatrix(data[.,5..7],t,info_t)) * theta'
    if (t==1) upd = lambda * panelsubmatrix(data[.,9],t,info_t) + tau * panelsubmatrix(data[.,3],t,info_t) + panelsubmatrix(data[.,4],t,info_t) + panelsubmatrix(data[.,5..7],t,info_t)*beta' + wx_theta + panelsubmatrix(data[.,8],t,info_t)
    else upd = lambda * panelsubmatrix(Wy,(t-1),info_t) + tau* panelsubmatrix(y,(t-1),info_t) + panelsubmatrix(data[.,4],t,info_t) + panelsubmatrix(data[.,5..7],t,info_t)*beta' + wx_theta + panelsubmatrix(data[.,8],t,info_t)
    upd_y = inv_rho * upd
    updWy = W*upd_y
    y = y \ upd_y
    Wy = Wy \ updWy
}
// Fix data to move out the burnin
data = data,y
data = data[((n*burnin)+1)..rows(data),.]
data[.,2] =  data[.,2]:-burnin

st_store(.,("id","t","y","x1","x2","x3","alpha"),
           (data[.,1],
           data[.,2],
           data[.,10],
           data[.,5],
           data[.,6],
           data[.,7],
           data[.,4]))
}

real matrix wrook(n)
{
nn=n*n
W=J(nn,nn,0)
for(i=1;i<=nn;i++) {
    for(j=1;j<=nn;j++) {
        if(abs(i-j)==1 | abs(i-j)==n) W[i,j]=1
    }
}
tempw=0
for(i=1;i<=nn;i++) {
    for(j=1;j<=nn;j++) {
        tempw=tempw+W[i,j]
    }
    W[i,.]=W[i,.]/tempw  /* W is normalized */
    tempw=0
}
return(W)
}

end

* ---------------------------------------------------------------------------
* Stata helpers
* ---------------------------------------------------------------------------
tempname _rfh
file open `_rfh' using "$OUT/runs.csv", write replace text
file write `_rfh' "name,rc,converged" _n
file close `_rfh'

program define gp_log_run
    args name rc conv
    tempname fh
    file open `fh' using "$OUT/runs.csv", write append text
    file write `fh' "`name',`rc',`conv'" _n
    file close `fh'
end

program define gp_export_scalars
    args name
    tempname fh
    file open `fh' using "$OUT/`name'_scalars.csv", write replace text
    file write `fh' "name,value" _n
    local sc : e(scalars)
    foreach s of local sc {
        file write `fh' "`s'," %21.15g (e(`s')) _n
    }
    file close `fh'
end

* run_est <name> <estimation command ...>
program define run_est
    gettoken name 0 : 0
    display _n as text "{hline 100}" _n as result "RUN `name'" _n as text "{hline 100}"
    global GP_LAST_OK 0
    capture noisily `0'
    local rc = _rc
    if `rc' {
        display as error "RUN `name' FAILED (rc = `rc')"
        gp_log_run `name' `rc' .
        exit
    }
    local conv = e(converged)
    ereturn list
    mata: _gp_export_est("`name'", "$OUT")
    gp_export_scalars `name'
    gp_log_run `name' 0 `conv'
    global GP_LAST_OK 1
end

* gp_export_alpha <name> <panelvar>: individual fixed effects of the last run
program define gp_export_alpha
    args name idvar
    if "$GP_LAST_OK" != "1" exit
    capture drop __alpha
    capture noisily predict double __alpha if e(sample), a
    if _rc {
        display as error "predict a failed for `name'"
        exit
    }
    preserve
    quietly keep if !missing(__alpha)
    collapse (mean) alpha = __alpha (sd) alpha_sd = __alpha, by(`idvar')
    format alpha alpha_sd %21.15g
    export delimited `idvar' alpha alpha_sd using "$OUT/`name'_alpha.csv", replace datafmt
    restore
    drop __alpha
end

* gp_export_test <name>: r(chi2), r(df), r(p) of the last test / testnl
program define gp_export_test
    args name
    tempname fh
    file open `fh' using "$OUT/`name'.csv", write replace text
    file write `fh' "chi2,df,p" _n
    file write `fh' %21.15g (r(chi2)) "," %21.15g (r(df)) "," %21.15g (r(p)) _n
    file close `fh'
end

* ===========================================================================
* A. Cigarette demand (Baltagi), 46 states x 30 years -- tutorial workflow
* ===========================================================================
local CIG "https://raw.githubusercontent.com/quarcs-lab/data-open/4636fe2be9a9048c8ffcf306562baf29692f2e31/cigar"

* xsmle pairs row k of W with the k-th smallest panel id, so the W edge lists
* are written with the matching state codes (not row numbers).
use "`CIG'/baltagi_cigar.dta", clear
describe
xtset state year
xtsum logc logp logy
mata: cig_ids = uniqrows(st_data(., "state"))

preserve
use "`CIG'/Wct_bin.dta", clear
describe
unab mvars : m1-m46
mata: _gp_export_W(st_data(., tokens(st_local("mvars"))), "$OUT/cig_W_binary.csv", cig_ids)
spmat dta Wst m1-m46, norm(row) replace
spmat summarize Wst, links
spmat getmatrix Wst WstM
mata: _gp_export_W(WstM, "$OUT/cig_W_row.csv", cig_ids)
restore

* xtset sorts by (state, year); the spatial lags need (year, state) order
sort year state
mata: _gp_splag("logp", "W_logp", WstM)
mata: _gp_splag("logy", "W_logy", WstM)
xtset state year
preserve
keep state year logc logp logy W_logp W_logy
format logc logp logy W_logp W_logy %21.15g
export delimited using "$OUT/cig_data.csv", replace datafmt
restore

* -- A1. tutorial sections 4, 6, 7 (valid xsmle syntax) --------------------
run_est cig_pool        reg logc logp logy
run_est cig_xtfe_ind    xtreg logc logp logy, fe
run_est cig_ols_time    reg logc logp logy i.year
run_est cig_xtfe_both   xtreg logc logp logy i.year, fe
set seed 20250620
run_est cig_sdm_both_sim        xsmle logc logp logy, fe type(both) wmat(Wst) model(sdm) effects nsim(999) nolog
set seed 20250620
run_est cig_sdm_both_leeyu_sim  xsmle logc logp logy, fe type(both, leeyu) wmat(Wst) model(sdm) effects nsim(999) nolog
* the tutorial's own spelling, logged to document how xsmle treats it
set seed 20250620
run_est cig_sdm_both_leeyu_tutsyntax xsmle logc logp logy, fe type(both) leeyu wmat(Wst) model(sdm) effects nsim(999) nolog
run_est cig_sdm_both_none       xsmle logc logp logy, fe type(both) wmat(Wst) model(sdm) effects vceeffects(none) nolog

* Wald tests (tutorial section 7) on the Lee-Yu and on the plain two-way SDM
foreach v in both_leeyu both {
    if "`v'" == "both_leeyu" local ty "type(both, leeyu)"
    else local ty "type(both)"
    capture noisily {
        quietly xsmle logc logp logy, fe `ty' wmat(Wst) model(sdm) nolog
        test (_b[Wx:logp] = 0) (_b[Wx:logy] = 0)
        gp_export_test cig_wald_theta0_`v'
        test (_b[Spatial:rho] = 0)
        gp_export_test cig_wald_rho0_`v'
        testnl (_b[Wx:logp] = -_b[Spatial:rho]*_b[Main:logp]) (_b[Wx:logy] = -_b[Spatial:rho]*_b[Main:logy])
        gp_export_test cig_wald_common_`v'
    }
}

* -- A2. static grid: model x FE type, delta-method effects -----------------
foreach t in ind time both {
    run_est cig_sar_`t'   xsmle logc logp logy, fe type(`t') wmat(Wst) model(sar) effects vceeffects(dm) nolog
    if "`t'" == "ind" gp_export_alpha cig_sar_`t' state
    run_est cig_sdm_`t'   xsmle logc logp logy, fe type(`t') wmat(Wst) model(sdm) effects vceeffects(dm) nolog
    if "`t'" == "ind" gp_export_alpha cig_sdm_`t' state
    run_est cig_sem_`t'   xsmle logc logp logy, fe type(`t') emat(Wst) model(sem) nolog
    run_est cig_sac_`t'   xsmle logc logp logy, fe type(`t') wmat(Wst) emat(Wst) model(sac) effects vceeffects(dm) nolog
    * SDEM = SEM with spatially lagged regressors added by hand
    run_est cig_sdem_`t'  xsmle logc logp logy W_logp W_logy, fe type(`t') emat(Wst) model(sem) nolog
    run_est cig_sdm_`t'_leeyu xsmle logc logp logy, fe type(`t', leeyu) wmat(Wst) model(sdm) effects vceeffects(dm) nolog
}
run_est cig_sar_ind_leeyu  xsmle logc logp logy, fe type(ind, leeyu) wmat(Wst) model(sar) effects vceeffects(dm) nolog
run_est cig_sem_ind_leeyu  xsmle logc logp logy, fe type(ind, leeyu) emat(Wst) model(sem) nolog
run_est cig_sac_ind_leeyu  xsmle logc logp logy, fe type(ind, leeyu) wmat(Wst) emat(Wst) model(sac) effects vceeffects(dm) nolog
run_est cig_sdem_ind_leeyu xsmle logc logp logy W_logp W_logy, fe type(ind, leeyu) emat(Wst) model(sem) nolog

* -- A3. dynamic grid (tutorial section 8): dlag x FE type ------------------
foreach t in ind time both {
    forvalues d = 1/3 {
        run_est cig_sdm_`t'_dlag`d' xsmle logc logp logy, fe type(`t') dlag(`d') wmat(Wst) model(sdm) effects vceeffects(dm) nolog
        run_est cig_sar_`t'_dlag`d' xsmle logc logp logy, fe type(`t') dlag(`d') wmat(Wst) model(sar) effects vceeffects(dm) nolog
    }
}

* -- A4. variance estimators -----------------------------------------------
run_est cig_sdm_both_robust   xsmle logc logp logy, fe type(both) wmat(Wst) model(sdm) effects vceeffects(dm) vce(robust) nolog
run_est cig_sdm_both_cluster  xsmle logc logp logy, fe type(both) wmat(Wst) model(sdm) effects vceeffects(dm) vce(cluster state) nolog
run_est cig_sdm_both_dkraay   xsmle logc logp logy, fe type(both) wmat(Wst) model(sdm) effects vceeffects(dm) vce(dkraay) nolog
run_est cig_sdm_both_dkraay3  xsmle logc logp logy, fe type(both) wmat(Wst) model(sdm) effects vceeffects(dm) vce(dkraay 3) nolog
run_est cig_sdm_ind_robust    xsmle logc logp logy, fe type(ind) wmat(Wst) model(sdm) effects vceeffects(dm) vce(robust) nolog
run_est cig_sdm_ind_dkraay3   xsmle logc logp logy, fe type(ind) wmat(Wst) model(sdm) effects vceeffects(dm) vce(dkraay 3) nolog
run_est cig_sar_both_robust   xsmle logc logp logy, fe type(both) wmat(Wst) model(sar) effects vceeffects(dm) vce(robust) nolog
run_est cig_sem_both_robust   xsmle logc logp logy, fe type(both) emat(Wst) model(sem) vce(robust) nolog
run_est cig_sac_both_robust   xsmle logc logp logy, fe type(both) wmat(Wst) emat(Wst) model(sac) effects vceeffects(dm) vce(robust) nolog
run_est cig_sdm_ind_leeyu_robust xsmle logc logp logy, fe type(ind, leeyu) wmat(Wst) model(sdm) effects vceeffects(dm) vce(robust) nolog
run_est cig_sdm_both_dlag1_robust xsmle logc logp logy, fe type(both) dlag(1) wmat(Wst) model(sdm) effects vceeffects(dm) vce(robust) nolog
run_est cig_sdm_both_dlag3_dkraay3 xsmle logc logp logy, fe type(both) dlag(3) wmat(Wst) model(sdm) effects vceeffects(dm) vce(dkraay 3) nolog

* -- A5. durbin() subsets, incl. a spatial-lag-only regressor ---------------
run_est cig_sdm_both_durbin_logp xsmle logc logp logy, fe type(both) wmat(Wst) model(sdm) durbin(logp) effects vceeffects(dm) nolog
run_est cig_sdm_both_wxonly      xsmle logc logp, fe type(both) wmat(Wst) model(sdm) durbin(logy) effects vceeffects(dm) nolog

* ===========================================================================
* B. Residential electricity demand (paper section 4.2, Tables 5-7)
* ===========================================================================
use state_spatial_dbf.dta, clear
preserve
keep state_id sref state x_cent y_cent
format x_cent y_cent %21.15g
export delimited using "$OUT/el_states.csv", replace datafmt
restore
drop NAME_1-Shape_Area
sort sref
tempfile temp
save "`temp'", replace

capture noisily spmat use wstate_rook using wstate_rook.spmat, replace
if _rc spmat use wstate_rook using wstate_rook.spmat
spmat summarize wstate_rook, links
capture noisily spmat getmatrix wstate_rook wn_rook, id(wn_ids)
if _rc {
    spmat getmatrix wstate_rook wn_rook
    mata: wn_ids = (1::rows(wn_rook))
}
mata: _gp_export_W(wn_rook, "$OUT/el_W.csv", wn_ids)
matrix WN_rook = J(49, 49, .)
mata: st_replacematrix("WN_rook", wn_rook)

use state_power_demand.dta, clear
sort sref year
merge m:1 sref using "`temp'"
tab _merge
drop _merge
sort year state_id
gen sales_rpop = sales_res/pop_tot
gen hunit_pop = hunit/pop_tot
gen ln_sales_rpop = ln_sales_res-ln_pop_tot
gen ln_hunit_pop = ln_hunit-ln_pop_tot
tsset state_id year

local ey ln_sales_rpop ln_rinc_cap ln_gprice_res ln_hunit_pop ln_degday_cool ln_degday_heat
preserve
keep state_id sref year `ey' ln_gprice_tot
format `ey' ln_gprice_tot %21.15g
export delimited using "$OUT/el_data.csv", replace datafmt
restore

* paper specifications (robust = cluster by state)
run_est el_xt    xtreg `ey', fe robust
run_est el_xt_oim xtreg `ey', fe
run_est el_sar   xsmle `ey', wmatrix(WN_rook) model(sar) fe effects vceeffects(dm) robust nolog
run_est el_dsar  xsmle `ey', wmatrix(WN_rook) model(sar) dlag(1) fe effects vceeffects(dm) robust nolog
run_est el_sdm   xsmle `ey', wmatrix(WN_rook) model(sdm) durbin(ln_gprice_tot) fe effects vceeffects(dm) robust nolog
run_est el_dsdm  xsmle `ey', wmatrix(WN_rook) model(sdm) durbin(ln_gprice_tot) dlag(1) fe effects vceeffects(dm) robust nolog
run_est el_sem   xsmle `ey', ematrix(WN_rook) model(sem) fe robust nolog
run_est el_sac   xsmle `ey', wmatrix(WN_rook) ematrix(WN_rook) model(sac) fe effects vceeffects(dm) robust nolog
* OIM twins
run_est el_sar_oim   xsmle `ey', wmatrix(WN_rook) model(sar) fe effects vceeffects(dm) nolog
gp_export_alpha el_sar_oim state_id
run_est el_dsar_oim  xsmle `ey', wmatrix(WN_rook) model(sar) dlag(1) fe effects vceeffects(dm) nolog
run_est el_sdm_oim   xsmle `ey', wmatrix(WN_rook) model(sdm) durbin(ln_gprice_tot) fe effects vceeffects(dm) nolog
run_est el_dsdm_oim  xsmle `ey', wmatrix(WN_rook) model(sdm) durbin(ln_gprice_tot) dlag(1) fe effects vceeffects(dm) nolog
run_est el_sem_oim   xsmle `ey', ematrix(WN_rook) model(sem) fe nolog
run_est el_sac_oim   xsmle `ey', wmatrix(WN_rook) ematrix(WN_rook) model(sac) fe effects vceeffects(dm) nolog

* ===========================================================================
* D. Migration & unemployment, 164 NUTS2 x 2007-2012 (2022 Nagoya workshop)
*    Full-precision reruns of the workshop's genuine xsmle runs. Needs
*    workshop/migr_unemp_long.dta and workshop/W5bin.txt next to this run.
* ===========================================================================
capture confirm file "workshop/migr_unemp_long.dta"
local has_ws = (_rc == 0)
capture confirm file "workshop/W5bin.txt"
local has_ws = `has_ws' & (_rc == 0)
if `has_ws' {
    insheet using "workshop/W5bin.txt", delim(" ") clear
    drop in 1
    mata: ws_ids = st_data(., "v1")
    unab wvars : v2-v165
    mata: _gp_export_W(st_data(., tokens(st_local("wvars"))), "$OUT/ws_W_binary.csv", ws_ids)
    spmat dta W5_st v2-v165, norm(row) replace
    spmat summarize W5_st, links
    spmat getmatrix W5_st W5M

    use "workshop/migr_unemp_long.dta", clear
    keep _ID year NM U
    sort year _ID
    mata: _gp_splag("NM", "W_NM", W5M)
    xtset _ID year
    quietly tab year, gen(t)
    preserve
    keep _ID year U NM W_NM
    format U NM W_NM %21.15g
    export delimited using "$OUT/ws_data.csv", replace datafmt
    restore

    run_est ws_sar_ind          xsmle U NM, fe type(ind) wmat(W5_st) mod(sar) effects vceeffects(dm) nolog
    gp_export_alpha ws_sar_ind _ID
    run_est ws_sar_time         xsmle U NM, fe type(time) wmat(W5_st) mod(sar) effects vceeffects(dm) nolog
    run_est ws_sar_both         xsmle U NM, fe type(both) wmat(W5_st) mod(sar) effects vceeffects(dm) nolog
    run_est ws_sar_both_leeyu   xsmle U NM, fe type(both, leeyu) wmat(W5_st) mod(sar) effects vceeffects(dm) nolog
    run_est ws_sar_ind_leeyu    xsmle U NM, fe type(ind, leeyu) wmat(W5_st) mod(sar) effects vceeffects(dm) nolog
    run_est ws_sar_indt_leeyu   xsmle U NM t2-t6, fe type(ind, leeyu) wmat(W5_st) mod(sar) effects vceeffects(dm) nolog
    run_est ws_sem_both         xsmle U NM, fe type(both) emat(W5_st) mod(sem) nolog
    run_est ws_sem_both_leeyu   xsmle U NM, fe type(both, leeyu) emat(W5_st) mod(sem) nolog
    run_est ws_sem_indt_leeyu   xsmle U NM t2-t6, fe type(ind, leeyu) emat(W5_st) mod(sem) nolog
    run_est ws_sac_ind          xsmle U NM, fe wmat(W5_st) emat(W5_st) mod(sac) effects vceeffects(dm) nolog
    run_est ws_sdm_ind          xsmle U NM, fe type(ind) wmat(W5_st) mod(sdm) effects vceeffects(dm) nolog
    run_est ws_sdm_both         xsmle U NM, fe type(both) wmat(W5_st) mod(sdm) effects vceeffects(dm) nolog
    run_est ws_sdm_both_leeyu   xsmle U NM, fe type(both, leeyu) wmat(W5_st) mod(sdm) effects vceeffects(dm) nolog
    run_est ws_sdem_indt        xsmle U NM W_NM t2-t6, fe type(ind) emat(W5_st) mod(sem) nolog
    run_est ws_sdem_indt_leeyu_r xsmle U NM W_NM t2-t6, fe type(ind, leeyu) emat(W5_st) mod(sem) nolog robust
    run_est ws_sdm_indt_leeyu_r xsmle U NM t2-t6, fe type(ind, leeyu) wmat(W5_st) mod(sdm) durbin(NM) effects vceeffects(dm) nolog robust
    run_est ws_sar_indt_leeyu_r xsmle U NM t2-t6, fe type(ind, leeyu) wmat(W5_st) mod(sar) effects vceeffects(dm) nolog robust
    run_est ws_sac_indt_leeyu_r xsmle U NM t2-t6, fe type(ind, leeyu) wmat(W5_st) emat(W5_st) mod(sac) effects vceeffects(dm) nolog robust
    forvalues d = 1/3 {
        run_est ws_sdm_ind_dlag`d' xsmle U NM, dlag(`d') fe type(ind) wmat(W5_st) mod(sdm) effects vceeffects(dm) nolog
    }
}
else {
    display as error "Section D skipped: workshop/migr_unemp_long.dta or workshop/W5bin.txt not found"
}

* ===========================================================================
* C. Simulated data (paper section 4.1)
* ===========================================================================
* C1. FE SDM, n = 188 (ASL contiguity), T = 5
use asl_contiguity_mat_ns.dta, clear
spmat dta W W*, replace normalize(row)
spmat summarize W, links
spmat getmatrix W Wmata
mata: _gp_export_W(Wmata, "$OUT/sim1_W.csv", (1::rows(Wmata)))

clear
set obs 940
foreach v in id t y x1 x2 x3 alpha z {
    quietly gen `v' = .
}
mata: beta = (.5, -.3, -.2)
mata: theta = (.3, .6, .9)
capture noisily mata: sim_data_durbin(12345, 188, 5, .3, beta, theta, 1, Wmata, "ind", 0.4)
local rc_sim1 = _rc
if `rc_sim1' {
    display as error "sim_data_durbin failed (rc = `rc_sim1'): section C1 skipped"
    gp_log_run sim1_dgp `rc_sim1' .
}
else {
    xtset id t
    preserve
    format y x1 x2 x3 alpha z %21.15g
    export delimited id t y x1 x2 x3 alpha z using "$OUT/sim1_data.csv", replace datafmt
    restore

    run_est sim1_sdm_fe_ind      xsmle y x1 x2 x3, wmat(W) model(sdm) fe type(ind) nolog
    gp_export_alpha sim1_sdm_fe_ind id
    run_est sim1_sdm_fe_ind_eff  xsmle y x1 x2 x3, wmat(W) model(sdm) fe type(ind) effects vceeffects(dm) nolog
    run_est sim1_sac_fe_ind      xsmle y x1 x2 x3, wmat(W) emat(W) model(sac) fe type(ind) nolog
    run_est sim1_sdm_fe_both     xsmle y x1 x2 x3, wmat(W) model(sdm) fe type(both) effects vceeffects(dm) nolog
}

* C2. dynamic FE SDM, 14 x 14 rook lattice (n = 196), T = 10
clear
set obs 1960
foreach v in id t y x1 x2 x3 alpha {
    quietly gen `v' = .
}
mata: Wrook = wrook(14)
capture noisily spmat putmatrix Wspmat Wrook, replace
if _rc spmat putmatrix Wspmat Wrook
mata: _gp_export_W(Wrook, "$OUT/sim2_W.csv", (1::rows(Wrook)))
capture noisily mata: sim_data_sdm_yu_dejong_lee(12345, 196, 10, .2, .3, .3, beta, theta, 1, Wrook, .4)
local rc_sim2 = _rc
if `rc_sim2' {
    display as error "sim_data_sdm_yu_dejong_lee failed (rc = `rc_sim2'): section C2 skipped"
    gp_log_run sim2_dgp `rc_sim2' .
}
else {
    xtset id t
    preserve
    format y x1 x2 x3 alpha %21.15g
    export delimited id t y x1 x2 x3 alpha using "$OUT/sim2_data.csv", replace datafmt
    restore

    set seed 20250620
    run_est sim2_dsdm_dlag3_sim   xsmle y x1 x2 x3, wmat(Wspmat) model(sdm) fe dlag(3) effects nolog
    run_est sim2_dsdm_dlag3_none  xsmle y x1 x2 x3, wmat(Wspmat) model(sdm) fe dlag(3) effects vceeffects(none) nolog
    run_est sim2_dsdm_dlag3_dm    xsmle y x1 x2 x3, wmat(Wspmat) model(sdm) fe dlag(3) effects vceeffects(dm) nolog
    run_est sim2_dsdm_dlag1_dm    xsmle y x1 x2 x3, wmat(Wspmat) model(sdm) fe dlag(1) effects vceeffects(dm) nolog
    run_est sim2_dsdm_dlag2_dm    xsmle y x1 x2 x3, wmat(Wspmat) model(sdm) fe dlag(2) effects vceeffects(dm) nolog
    run_est sim2_dsar_dlag3_dm    xsmle y x1 x2 x3, wmat(Wspmat) model(sar) fe dlag(3) effects vceeffects(dm) nolog
    run_est sim2_dsdm_dlag3_both_dm xsmle y x1 x2 x3, wmat(Wspmat) model(sdm) fe type(both) dlag(3) effects vceeffects(dm) nolog
    run_est sim2_sdm_static_dm    xsmle y x1 x2 x3, wmat(Wspmat) model(sdm) fe effects vceeffects(dm) nolog
}

* ---------------------------------------------------------------------------
display _n as result "Done. Send back the folder: " c(pwd) "/$OUT"
type "$OUT/runs.csv"
log close gp
