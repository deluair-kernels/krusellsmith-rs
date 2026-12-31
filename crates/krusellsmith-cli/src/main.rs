use krusellsmith_core::*;
const USAGE: &str = "use empirical FILE [column] | histogram | panel [agents] | vfi | linear [order] [observations]";
fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let model = Model::default();
    let mut config = Config::default();
    match args.next().as_deref() {
        Some("empirical") => {
            let file = args.next().ok_or("expected CSV or JSON file")?;
            let column = args.next().unwrap_or_else(|| "GDPC1".into());
            if args.next().is_some() {
                return Err("unexpected argument");
            }
            return empirical_report(&file, &column);
        }
        Some("linear") => {
            let order = args
                .next()
                .unwrap_or("2".into())
                .parse()
                .map_err(|_| "invalid order")?;
            let solution = model.perturb(0, order, 0.9)?;
            println!(
                "K={} residual={} transition (columns)={:?}",
                solution.capital, solution.residual, solution.transition
            );
            if let Some(file) = args.next() {
                if args.next().is_some() {
                    return Err("unexpected argument");
                }
                let input =
                    std::fs::read_to_string(file).map_err(|_| "cannot read observations")?;
                let data = input
                    .split_whitespace()
                    .map(|s| s.parse().map_err(|_| "invalid observation"))
                    .collect::<Result<Vec<f64>>>()?;
                println!(
                    "log likelihood={}",
                    solution.likelihood(&data, 0.01, 0.001)?
                );
            }
            return Ok(());
        }
        Some("panel") => {
            config.engine = Engine::Panel(
                args.next()
                    .unwrap_or("100000".into())
                    .parse()
                    .map_err(|_| "invalid panel size")?,
            )
        }
        Some("vfi") => {
            config.method = Method::Vfi;
            config.tolerance = 0.001;
            config.damping = 0.25;
        }
        None | Some("histogram") => {}
        _ => return Err(USAGE),
    }
    if args.next().is_some() {
        return Err("unexpected argument");
    }
    let eq = model.equilibrium([[0.05, 0.97]; 2], config)?;
    println!(
        "iterations={} law={:?} residual={} {:?}",
        eq.iterations, eq.policy.law, eq.residual, eq.diagnostics
    );
    println!("{:?}", eq.policy.euler_errors()?);
    let holdout = eq
        .policy
        .simulate(config.engine, config.periods, config.seed.wrapping_add(1))?
        .diagnose(eq.policy.law, config.burn)?;
    println!(
        "holdout_mean_abs_log={} holdout_max_abs_log={} holdout_rms_one_step={}",
        holdout.mean_abs_log, holdout.max_abs_log, holdout.rms_one_step
    );
    for z in 0..2 {
        let (reg, t) = eq.path.regression(z, config.burn)?;
        let se = reg
            .covariance(inference::Se::Hac(4, &t))?
            .diagonal()
            .map(f64::sqrt);
        println!("regime={z} n={} HAC4={:?}", t.len(), se.as_slice());
    }
    Ok(())
}

fn empirical_report(file: &str, column: &str) -> Result<()> {
    use inference::Se;
    use serde_json::json;
    let data = empirical::series(file, column)?;
    let trend = empirical::log_trend(&data)?;
    if trend.times.len() <= trend.fit.rank
        || trend.fit.residuals.norm() <= 1e-12 * (trend.times.len() as f64).sqrt()
    {
        return Err("insufficient variation around trend");
    }
    let model = Model::default().perturb(0, 2, 0.9)?;
    let grid = profile::ratios();
    let mut scores = vec![profile::Estimate::default(); grid.len()];
    profile::OutputFilter::new(&model)?.parallel(&trend.cycle, &grid, &mut scores)?;
    let (index, best) = scores
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.log_likelihood.total_cmp(&b.1.log_likelihood))
        .unwrap();
    let ll = model.output_likelihood(&trend.cycle, best.sigma, best.noise)?;
    if (ll - best.log_likelihood).abs() > 1e-10 * (1. + ll.abs()) {
        return Err("profile and scalar filter diverged");
    }
    let groups: Vec<_> = trend.times.iter().map(|t| t / 20).collect();
    let mut se = json!({});
    let mut unavailable = json!({});
    let mut add = |key: String, method| match trend.fit.covariance(method) {
        Ok(cov) => se[key] = json!(100. * cov[(1, 1)].sqrt()),
        Err(reason) => unavailable[key] = json!(reason),
    };
    add("OLS".into(), Se::Classical);
    for i in 0..=3 {
        add(format!("HC{i}"), Se::Hc(i));
    }
    add("HAC4".into(), Se::Hac(4, &trend.times));
    for i in 1..=3 {
        add(format!("CRV{i}"), Se::Cluster(i, &groups));
    }
    add(
        "pairs".into(),
        Se::Pairs {
            draws: 999,
            seed: 42,
        },
    );
    println!(
        "{}",
        json!({
            "periods":data.len(),"observed":trend.times.len(),
            "trend_log_pct":trend.fit.coefficients[1]*100.,"se_log_pct":se,"unavailable":unavailable,
            "rms_cycle_pct":100.*trend.fit.residuals.norm()/(trend.times.len() as f64).sqrt(),
            "sigma":best.sigma,"noise":best.noise,"ratio":grid[index],"grid_index":index,
            "boundary":index==0 || index+1==grid.len(),"log_likelihood":best.log_likelihood
        })
    );
    Ok(())
}
