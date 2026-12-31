//! One record per time step. Missing values leave a gap in the filter.
use crate::{inference::Regression, Result};
use nalgebra::{DMatrix, DVector};
use serde_json::Value;
use std::path::Path;

fn number(s: &str) -> Result<Option<f64>> {
    let s = s.trim();
    if ["", ".", "na", "n/a", "nan", "null"]
        .iter()
        .any(|v| s.eq_ignore_ascii_case(v))
    {
        return Ok(None);
    }
    let v: f64 = s.parse().map_err(|_| "invalid numeric field")?;
    if !v.is_finite() {
        return Err("infinite observation");
    }
    Ok(Some(v))
}

/// Accept CSV headers or a JSON array of records. Dates are never sorted or imputed.
pub fn series(path: impl AsRef<Path>, column: &str) -> Result<Vec<Option<f64>>> {
    let path = path.as_ref();
    let file = std::fs::File::open(path).map_err(|_| "cannot open input")?;
    let data: Vec<Option<f64>> = if path
        .extension()
        .is_some_and(|s| s.eq_ignore_ascii_case("json"))
    {
        let value: Value = serde_json::from_reader(file).map_err(|_| "invalid JSON")?;
        value
            .as_array()
            .ok_or("expected array of records")?
            .iter()
            .map(|row| match row.get(column) {
                Some(Value::Null) => Ok(None),
                Some(Value::String(s)) => number(s),
                Some(Value::Number(n)) => n.as_f64().map(Some).ok_or("invalid number"),
                _ => Err("missing column or invalid field type"),
            })
            .collect::<Result<_>>()?
    } else {
        let mut r = csv::ReaderBuilder::new()
            .trim(csv::Trim::All)
            .from_reader(file);
        let headers = r.headers().map_err(|_| "invalid CSV header")?;
        let mut indices = headers.iter().enumerate().filter(|(_, v)| *v == column);
        let i = indices.next().ok_or("unknown CSV column")?.0;
        if indices.next().is_some() {
            return Err("ambiguous CSV column");
        }
        r.records()
            .map(|row| number(&row.map_err(|_| "malformed CSV record")?[i]))
            .collect::<Result<_>>()?
    };
    if data.iter().all(Option::is_none) {
        return Err("no observations");
    }
    Ok(data)
}

pub struct Trend {
    pub fit: Regression,
    pub times: Vec<usize>,
    pub cycle: Vec<Option<f64>>,
}
pub fn log_trend(data: &[Option<f64>]) -> Result<Trend> {
    let mut times = Vec::new();
    let mut y = Vec::new();
    for (t, v) in data.iter().enumerate() {
        if let Some(level) = v {
            if !level.is_finite() || *level <= 0. {
                return Err("expected finite positive levels");
            }
            times.push(t);
            y.push(level.ln());
        }
    }
    let x = DMatrix::from_fn(
        times.len(),
        2,
        |i, j| if j == 0 { 1. } else { times[i] as f64 },
    );
    let fit = Regression::fit(x, DVector::from_vec(y))?;
    let mut cycle = vec![None; data.len()];
    for (&t, &v) in times.iter().zip(fit.residuals.iter()) {
        cycle[t] = Some(v)
    }
    Ok(Trend { fit, times, cycle })
}
