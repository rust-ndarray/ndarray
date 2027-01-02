#![allow(
    clippy::many_single_char_names, clippy::deref_addrof, clippy::unreadable_literal, clippy::float_cmp
)]

use ndarray::prelude::*;

#[test]
fn chunks()
{
    use ndarray::NdProducer;
    let a = Array1::from_iter(0..100)
        .into_shape_with_order((10, 10))
        .unwrap();

    let (m, n) = a.dim();
    for i in 1..=m {
        for j in 1..=n {
            let c = a.exact_chunks((i, j));

            let ly = n / j;
            for (index, elt) in c.into_iter().enumerate() {
                assert_eq!(elt.dim(), (i, j));
                let cindex = (index / ly, index % ly);
                let cx = (cindex.0 * i) as isize;
                let cy = (cindex.1 * j) as isize;
                assert_eq!(
                    elt,
                    a.slice(s![cx.., cy..])
                        .slice(s![..i as isize, ..j as isize])
                );
            }
            let c = a.exact_chunks((i, j));
            assert_eq!(c.into_iter().count(), (m / i) * (n / j));

            let c = a.exact_chunks((i, j));
            let (c1, c2) = c.split_at(Axis(0), (m / i) / 2);
            assert_eq!(c1.into_iter().count(), ((m / i) / 2) * (n / j));
            assert_eq!(c2.into_iter().count(), (m / i - (m / i) / 2) * (n / j));
        }
    }
    let c = a.exact_chunks((m + 1, n));
    assert_eq!(c.raw_dim().size(), 0);
    assert_eq!(c.into_iter().count(), 0);
}

#[should_panic]
#[test]
fn chunks_different_size_1()
{
    let a = Array::<f32, _>::zeros(vec![2, 3]);
    a.exact_chunks(vec![2]);
}

#[test]
fn chunks_ok_size()
{
    let mut a = Array::<f32, _>::zeros(vec![2, 3]);
    a.fill(1.);
    let mut c = 0;
    for elt in a.exact_chunks(vec![2, 1]) {
        assert!(elt.iter().all(|&x| x == 1.));
        assert_eq!(elt.shape(), &[2, 1]);
        c += 1;
    }
    assert_eq!(c, 3);
}

#[should_panic]
#[test]
fn chunks_different_size_2()
{
    let a = Array::<f32, _>::zeros(vec![2, 3]);
    a.exact_chunks(vec![2, 3, 4]);
}

#[test]
fn chunks_mut()
{
    let mut a = Array::zeros((7, 8));
    for (i, mut chunk) in a.exact_chunks_mut((2, 3)).into_iter().enumerate() {
        chunk.fill(i);
    }
    println!("{:?}", a);
    let ans = array![
        [0, 0, 0, 1, 1, 1, 0, 0],
        [0, 0, 0, 1, 1, 1, 0, 0],
        [2, 2, 2, 3, 3, 3, 0, 0],
        [2, 2, 2, 3, 3, 3, 0, 0],
        [4, 4, 4, 5, 5, 5, 0, 0],
        [4, 4, 4, 5, 5, 5, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0]
    ];
    assert_eq!(a, ans);
}

#[should_panic]
#[test]
fn chunks_different_size_3()
{
    let mut a = Array::<f32, _>::zeros(vec![2, 3]);
    a.exact_chunks_mut(vec![2, 3, 4]);
}

#[test]
fn exact_chunks_into_view()
{
    let arr = Array::from_iter(0..16)
        .into_shape_with_order((4, 4))
        .unwrap();
    let chunks = arr.exact_chunks((2, 2)).into_view();
    assert_eq!(chunks.shape(), &[2, 2, 2, 2]);
    assert_eq!(chunks.slice(s![0, 0, .., ..]), arr.slice(s![0..2, 0..2]));
    assert_eq!(chunks.slice(s![0, 1, .., ..]), arr.slice(s![0..2, 2..4]));
    assert_eq!(chunks.slice(s![1, 0, .., ..]), arr.slice(s![2..4, 0..2]));
    assert_eq!(chunks.slice(s![1, 1, .., ..]), arr.slice(s![2..4, 2..4]));
}

#[test]
fn exact_chunks_into_view_skips_remainder()
{
    let arr = Array::from_iter(0..25)
        .into_shape_with_order((5, 5))
        .unwrap();
    let chunks = arr.exact_chunks((2, 2)).into_view();
    assert_eq!(chunks.shape(), &[2, 2, 2, 2]);
    assert_eq!(chunks.slice(s![1, 1, .., ..]), arr.slice(s![2..4, 2..4]));
}

#[test]
fn exact_chunks_into_view_dynamic()
{
    let arr = Array::from_iter(0..12)
        .into_shape_with_order(IxDyn(&[3, 4]))
        .unwrap();
    let chunks = arr.exact_chunks(IxDyn(&[2, 2])).into_view();
    assert_eq!(chunks.shape(), &[1, 2, 2, 2]);
    assert_eq!(chunks.slice(s![0, 1, .., ..]), arr.slice(s![0..2, 2..4]));
}

#[test]
fn exact_chunks_mut_into_view_mut()
{
    let mut arr = Array::zeros((5, 5));
    {
        let mut chunks = arr.exact_chunks_mut((2, 2)).into_view_mut();
        assert_eq!(chunks.shape(), &[2, 2, 2, 2]);
        chunks.slice_mut(s![0, 0, .., ..]).fill(1);
        chunks.slice_mut(s![0, 1, .., ..]).fill(2);
        chunks.slice_mut(s![1, 0, .., ..]).fill(3);
        chunks.slice_mut(s![1, 1, .., ..]).fill(4);
    }
    assert_eq!(
        arr,
        array![
            [1, 1, 2, 2, 0],
            [1, 1, 2, 2, 0],
            [3, 3, 4, 4, 0],
            [3, 3, 4, 4, 0],
            [0, 0, 0, 0, 0]
        ]
    );
}

#[test]
fn exact_chunks_into_view_empty_slice_is_safe()
{
    let arr = array![[0, 1], [2, 3]];
    let chunks = arr.exact_chunks((3, 3)).into_view();
    assert_eq!(chunks.shape(), &[0, 0, 3, 3]);
    assert_eq!(chunks.slice(s![.., .., 2, 2]).shape(), &[0, 0]);
}

#[test]
fn exact_chunks_mut_into_view_mut_empty_slice_is_safe()
{
    let mut arr = array![[0, 1], [2, 3]];
    let mut chunks = arr.exact_chunks_mut((3, 3)).into_view_mut();
    assert_eq!(chunks.shape(), &[0, 0, 3, 3]);
    assert_eq!(chunks.slice_mut(s![.., .., 2, 2]).shape(), &[0, 0]);
}

#[test]
fn exact_chunks_mut_into_view_mut_strided_view()
{
    let mut arr = Array::from_iter(0..36)
        .into_shape_with_order((6, 6))
        .unwrap();
    {
        let mut view = arr.slice_mut(s![..;2, ..;2]);
        let mut chunks = view.exact_chunks_mut((2, 2)).into_view_mut();
        assert_eq!(chunks.shape(), &[1, 1, 2, 2]);
        chunks.slice_mut(s![0, 0, .., ..]).fill(0);
    }
    assert_eq!(arr.slice(s![0..4;2, 0..4;2]), Array2::zeros((2, 2)));
}

#[test]
#[should_panic]
fn exact_chunks_into_view_overflow()
{
    let arr = array![[0, 1], [2, 3]];
    let _ = arr.exact_chunks((usize::MAX, 1)).into_view();
}

#[test]
#[should_panic]
fn exact_chunks_mut_into_view_mut_overflow()
{
    let mut arr = array![[0, 1], [2, 3]];
    let _ = arr.exact_chunks_mut((usize::MAX, 1)).into_view_mut();
}
