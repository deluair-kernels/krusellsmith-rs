use krusellsmith_core::*;
fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let model = Model::default();
    let mut config = Config::default();
    match args.next().as_deref() {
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
        _ => return Err("use histogram | panel [agents] | vfi | linear [order] [observations]"),
    }
    if args.next().is_some() {
        return Err("unexpected argument");
    }
    let eq = model.equilibrium([[0.05, 0.97]; 2], config)?;
    println!(
        "iterations={} law={:?} residual={} {:?}",
        eq.iterations, eq.policy.law, eq.residual, eq.diagnostics
    );
    Ok(())
}
