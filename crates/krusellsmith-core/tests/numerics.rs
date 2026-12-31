use krusellsmith_core::{empirical::*, inference::*, perturb::Family, profile::*, *};
use nalgebra::{DMatrix, DVector};

#[test]
fn readers_preserve_missing_dates_and_reject_bad_fields() {
    let dir = std::env::temp_dir().join(format!("ks-read-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let csv = dir.join("q.csv");
    let js = dir.join("q.json");
    std::fs::write(&csv, "note, Y\n\"a,b\",1\nx,NaN\nx,.\nx,\ny,4\nx,8\n").unwrap();
    std::fs::write(
        &js,
        r#"[{"Y":1},{"Y":null},{"Y":"NA"},{"Y":""},{"Y":"4"},{"Y":8}]"#,
    )
    .unwrap();
    let data = series(&csv, "Y").unwrap();
    assert_eq!(data, series(&js, "Y").unwrap());
    let fit = log_trend(&data).unwrap();
    assert_eq!(fit.times, [0, 4, 5]);
    assert!(fit.cycle[1].is_none());
    for text in ["Y,Y\n1,2", "Y\ninf", "Y\nhello", "Y\nNA", "Y,x\n1"] {
        std::fs::write(&csv, text).unwrap();
        assert!(series(&csv, "Y").is_err());
    }
    assert!(log_trend(&[Some(0.)]).is_err());
    std::fs::remove_file(csv).unwrap();
    std::fs::remove_file(js).unwrap();
    std::fs::remove_dir(dir).unwrap();
}

#[test]
fn singular_design_and_leverage() {
    let x = DMatrix::from_element(5, 2, 1.);
    let y = DVector::from_element(5, 4.);
    let fit = Regression::fit(x, y).unwrap();
    assert_eq!(fit.rank, 1);
    for v in fit.coefficients.iter() {
        assert!((v - 2.).abs() < 1e-12)
    }
    assert!(fit.covariance(Se::Hc(0)).is_err());
    let fit = Regression::fit(
        DMatrix::from_row_slice(3, 2, &[1., 0., 1., 0., 1., 1.]),
        DVector::from_vec(vec![1., 3., 4.]),
    )
    .unwrap();
    assert!(fit.covariance(Se::Hc(2)).is_err());
    assert!(fit.covariance(Se::Cluster(2, &[1, 1, 2])).is_err());
    assert!(fit.covariance(Se::Cluster(1, &[1, 1, 1])).is_err());
}

#[test]
fn inference_identities_and_time_gaps() {
    let data = series("../../data/GDPC1.csv", "GDPC1").unwrap();
    let trend = log_trend(&data).unwrap();
    let fit = trend.fit;
    let cov = |method| fit.covariance(method).unwrap();
    let times = &trend.times;
    assert_eq!(cov(Se::Hc(0)), cov(Se::Hac(0, times)));
    let gaps: Vec<_> = times.iter().map(|t| 5 * t).collect();
    assert_eq!(cov(Se::Hc(0)), cov(Se::Hac(4, &gaps)));
    let n = times.len() as f64;
    for (v, scale) in [(1, 1.), (2, 1.), (3, (n - 1.) / n)] {
        assert!((cov(Se::Hc(v)) * scale - cov(Se::Cluster(v, times))).norm() < 1e-14);
    }
    let bootstrap = || cov(Se::Pairs { draws: 30, seed: 1 });
    assert_eq!(bootstrap(), bootstrap());
}

#[test]
fn scalar_and_batched_likelihood_with_gaps() {
    let model = Model::default().perturb(0, 2, 0.9).unwrap();
    let filter = OutputFilter::new(&model).unwrap();
    let obs = [None, Some(0.02), None, None, Some(-0.01), Some(0.005)];
    let grid = &ratios()[..157];
    let mut out = vec![Estimate::default(); grid.len()];
    filter.parallel(&obs, grid, &mut out).unwrap();
    let mut serial = out.clone();
    filter.profile(&obs, grid, &mut serial).unwrap();
    for (a, b) in out.iter().zip(serial) {
        assert_eq!(a.log_likelihood, b.log_likelihood);
        let ll = model.output_likelihood(&obs, a.sigma, a.noise).unwrap();
        assert!((ll - a.log_likelihood).abs() < 1e-11);
        assert!(
            model
                .output_likelihood(&obs, 1.1 * a.sigma, 1.1 * a.noise)
                .unwrap()
                < ll
        );
    }
    assert!(model.output_likelihood(&[None], 0.1, 0.).is_err());
    assert!(filter.profile(&[Some(0.)], grid, &mut out).is_err());
    assert!(filter.profile(&obs, &[-1.], &mut out[..1]).is_err());
    assert!(filter.profile(&obs, &[f64::NAN], &mut out[..1]).is_err());
    // At t=2 with the first observation missing, both shocks enter Y.
    let h = model.output_loading();
    let impact: f64 = h
        .iter()
        .zip(&model.transition[20..])
        .map(|(a, b)| a * b)
        .sum();
    let variance = 0.01 * (1. + impact * impact);
    let expected = -0.5 * (std::f64::consts::TAU * variance).ln();
    assert!(
        (model.output_likelihood(&[None, Some(0.)], 0.1, 0.).unwrap() - expected).abs() < 1e-13
    );
}

#[test]
fn simulation_refit_and_euler_bounds() {
    let policy = Model::default()
        .solve([[0.05, 0.97]; 2], Method::Egm, 1e-7, 1500)
        .unwrap();
    assert!(policy.simulate(Engine::Panel(0), 1, 42).is_err());
    let path = policy.simulate(Engine::Histogram, 2000, 71).unwrap();
    let diagnostics = path.diagnose(policy.law, 100).unwrap();
    for (z, coeff) in diagnostics.fitted.iter().enumerate() {
        let (fit, t) = path.regression(z, 100).unwrap();
        for (j, value) in coeff.iter().enumerate() {
            assert!((fit.coefficients[j] - value).abs() < 1e-11)
        }
        assert!(fit.covariance(Se::Hac(4, &t)).unwrap()[(1, 1)] > 0.);
    }
    let errors = policy.euler_errors().unwrap();
    assert!(errors.max_relative < 0.001 && errors.floor_nodes > 0);
}
#[test]
fn invalid_model_and_moment_inputs() {
    let m = Model::default();
    let family = Family::new(&m.assets, 2).unwrap();
    assert!(family.project(&[0.8, 0.1]).is_err());
    assert!(family.project(&[0.2, f64::NAN]).is_err());
    assert!(m.solve([[0., 2.]; 2], Method::Egm, 0.001, 10).is_err());
    assert!(m.perturb(0, 2, 1.).is_err());
}
