use ndarray::Array;

#[test]
fn finite_extremes_stay_finite()
{
    let values = Array::geomspace(f32::MAX, 1.0f32, 3).unwrap();
    assert!(values.iter().all(|x| x.is_finite()), "{values:?}");
    assert_eq!(values[0], f32::MAX);
    assert_eq!(values[2], 1.0);
}

#[test]
fn endpoints_and_single_sample_are_exact()
{
    let values = Array::geomspace(-2.3f64, -10.3, 5).unwrap();
    assert_eq!(values[0], -2.3);
    assert_eq!(values[4], -10.3);
    assert_eq!(Array::geomspace(-2.3f64, -10.3, 1).unwrap()[0], -2.3);
}

#[test]
fn nearly_equal_extreme_endpoints_bound_interior()
{
    let high = f32::MAX;
    let low = f32::from_bits(high.to_bits() - 1);
    for (start, end) in [(low, high), (high, low), (-low, -high), (-high, -low)] {
        let values = Array::geomspace(start, end, 4).unwrap();
        assert_eq!(values[0], start);
        assert_eq!(values[3], end);
        assert!(values
            .iter()
            .all(|&x| x >= start.min(end) && x <= start.max(end)));
    }
    let values = Array::geomspace(high, high, 4).unwrap();
    assert!(values.iter().all(|&x| x == high));
}

#[test]
fn non_finite_inputs_keep_existing_behavior()
{
    let values = Array::geomspace(f64::INFINITY, f64::INFINITY, 3).unwrap();
    assert!(values.iter().all(|x| x.is_nan()));
    let values = Array::geomspace(1.0f64, f64::INFINITY, 2).unwrap();
    assert!(values[0].is_nan());
    assert_eq!(values[1], f64::INFINITY);
}
