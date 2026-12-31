use ndarray::prelude::*;
use ndarray::{ErrorKind, ShapeError};

#[test]
fn push_row()
{
    let mut a = Array::zeros((0, 4));
    a.push_row(aview1(&[0., 1., 2., 3.])).unwrap();
    a.push_row(aview1(&[4., 5., 6., 7.])).unwrap();
    assert_eq!(a.shape(), &[2, 4]);

    assert_eq!(a,
        array![[0., 1., 2., 3.],
               [4., 5., 6., 7.]]);

    assert_eq!(a.push_row(aview1(&[1.])),
        Err(ShapeError::from_kind(ErrorKind::IncompatibleShape)));
    assert_eq!(a.push_column(aview1(&[1.])),
        Err(ShapeError::from_kind(ErrorKind::IncompatibleShape)));
    assert_eq!(a.push_column(aview1(&[1., 2.])),
        Ok(()));
    assert_eq!(a,
        array![[0., 1., 2., 3., 1.],
               [4., 5., 6., 7., 2.]]);
}

#[test]
fn push_row_wrong_layout()
{
    let mut a = Array::zeros((0, 4));
    a.push_row(aview1(&[0., 1., 2., 3.])).unwrap();
    a.push_row(aview1(&[4., 5., 6., 7.])).unwrap();
    assert_eq!(a.shape(), &[2, 4]);

    assert_eq!(a,
        array![[0., 1., 2., 3.],
               [4., 5., 6., 7.]]);
    assert_eq!(a.strides(), &[4, 1]);

    // Changing the memory layout to fit the next append
    let mut a2 = a.clone();
    a2.push_column(aview1(&[1., 2.])).unwrap();
    assert_eq!(a2,
        array![[0., 1., 2., 3., 1.],
               [4., 5., 6., 7., 2.]]);
    assert_eq!(a2.strides(), &[1, 2]);

    // Clone the array

    let mut dim = a.raw_dim();
    dim[1] = 0;
    let mut b = Array::zeros(dim);
    b.append(Axis(1), a.view()).unwrap();
    assert_eq!(b.push_column(aview1(&[1., 2.])), Ok(()));
    assert_eq!(b,
        array![[0., 1., 2., 3., 1.],
               [4., 5., 6., 7., 2.]]);
}

#[test]
fn push_row_neg_stride_1()
{
    let mut a = Array::zeros((0, 4));
    a.push_row(aview1(&[0., 1., 2., 3.])).unwrap();
    a.push_row(aview1(&[4., 5., 6., 7.])).unwrap();
    assert_eq!(a.shape(), &[2, 4]);

    assert_eq!(a,
        array![[0., 1., 2., 3.],
               [4., 5., 6., 7.]]);
    assert_eq!(a.strides(), &[4, 1]);

    a.invert_axis(Axis(0));

    // Changing the memory layout to fit the next append
    let mut a2 = a.clone();
    println!("a = {:?}", a);
    println!("a2 = {:?}", a2);
    a2.push_column(aview1(&[1., 2.])).unwrap();
    assert_eq!(a2,
        array![[4., 5., 6., 7., 1.],
               [0., 1., 2., 3., 2.]]);
    assert_eq!(a2.strides(), &[1, 2]);

    a.invert_axis(Axis(1));
    let mut a3 = a.clone();
    a3.push_row(aview1(&[4., 5., 6., 7.])).unwrap();
    assert_eq!(a3,
        array![[7., 6., 5., 4.],
               [3., 2., 1., 0.],
               [4., 5., 6., 7.]]);
    assert_eq!(a3.strides(), &[4, 1]);

    a.invert_axis(Axis(0));
    let mut a4 = a.clone();
    a4.push_row(aview1(&[4., 5., 6., 7.])).unwrap();
    assert_eq!(a4,
        array![[3., 2., 1., 0.],
               [7., 6., 5., 4.],
               [4., 5., 6., 7.]]);
    assert_eq!(a4.strides(), &[4, -1]);
}

#[test]
fn push_row_neg_stride_2()
{
    let mut a = Array::zeros((0, 4));
    a.push_row(aview1(&[0., 1., 2., 3.])).unwrap();
    a.push_row(aview1(&[4., 5., 6., 7.])).unwrap();
    assert_eq!(a.shape(), &[2, 4]);

    assert_eq!(a,
        array![[0., 1., 2., 3.],
               [4., 5., 6., 7.]]);
    assert_eq!(a.strides(), &[4, 1]);

    a.invert_axis(Axis(1));

    // Changing the memory layout to fit the next append
    let mut a2 = a.clone();
    println!("a = {:?}", a);
    println!("a2 = {:?}", a2);
    a2.push_column(aview1(&[1., 2.])).unwrap();
    assert_eq!(a2,
        array![[3., 2., 1., 0., 1.],
               [7., 6., 5., 4., 2.]]);
    assert_eq!(a2.strides(), &[1, 2]);

    a.invert_axis(Axis(0));
    let mut a3 = a.clone();
    a3.push_row(aview1(&[4., 5., 6., 7.])).unwrap();
    assert_eq!(a3,
        array![[7., 6., 5., 4.],
               [3., 2., 1., 0.],
               [4., 5., 6., 7.]]);
    assert_eq!(a3.strides(), &[4, 1]);

    a.invert_axis(Axis(1));
    let mut a4 = a.clone();
    a4.push_row(aview1(&[4., 5., 6., 7.])).unwrap();
    assert_eq!(a4,
        array![[4., 5., 6., 7.],
               [0., 1., 2., 3.],
               [4., 5., 6., 7.]]);
    assert_eq!(a4.strides(), &[4, 1]);
}

#[test]
fn push_row_error()
{
    let mut a = Array::zeros((3, 4));

    assert_eq!(a.push_row(aview1(&[1.])),
        Err(ShapeError::from_kind(ErrorKind::IncompatibleShape)));
    assert_eq!(a.push_column(aview1(&[1.])),
        Err(ShapeError::from_kind(ErrorKind::IncompatibleShape)));
    assert_eq!(a.push_column(aview1(&[1., 2., 3.])),
        Ok(()));
    assert_eq!(a.t(),
        array![[0., 0., 0.],
               [0., 0., 0.],
               [0., 0., 0.],
               [0., 0., 0.],
               [1., 2., 3.]]);
}

#[test]
fn push_row_existing()
{
    let mut a = Array::zeros((1, 4));
    a.push_row(aview1(&[0., 1., 2., 3.])).unwrap();
    a.push_row(aview1(&[4., 5., 6., 7.])).unwrap();
    assert_eq!(a.shape(), &[3, 4]);

    assert_eq!(a,
        array![[0., 0., 0., 0.],
               [0., 1., 2., 3.],
               [4., 5., 6., 7.]]);

    assert_eq!(a.push_row(aview1(&[1.])),
        Err(ShapeError::from_kind(ErrorKind::IncompatibleShape)));
    assert_eq!(a.push_column(aview1(&[1.])),
        Err(ShapeError::from_kind(ErrorKind::IncompatibleShape)));
    assert_eq!(a.push_column(aview1(&[1., 2., 3.])),
        Ok(()));
    assert_eq!(a,
        array![[0., 0., 0., 0., 1.],
               [0., 1., 2., 3., 2.],
               [4., 5., 6., 7., 3.]]);
}

#[test]
fn push_row_col_len_1()
{
    // Test appending 1 row and then cols from shape 1 x 1
    let mut a = Array::zeros((1, 1));
    a.push_row(aview1(&[1.])).unwrap(); // shape 2 x 1
    a.push_column(aview1(&[2., 3.])).unwrap(); // shape 2 x 2
    assert_eq!(a.push_row(aview1(&[1.])),
        Err(ShapeError::from_kind(ErrorKind::IncompatibleShape)));
    //assert_eq!(a.push_row(aview1(&[1., 2.])), Err(ShapeError::from_kind(ErrorKind::IncompatibleLayout)));
    a.push_column(aview1(&[4., 5.])).unwrap(); // shape 2 x 3
    assert_eq!(a.shape(), &[2, 3]);

    assert_eq!(a,
        array![[0., 2., 4.],
               [1., 3., 5.]]);
}

#[test]
fn push_column()
{
    let mut a = Array::zeros((4, 0));
    a.push_column(aview1(&[0., 1., 2., 3.])).unwrap();
    a.push_column(aview1(&[4., 5., 6., 7.])).unwrap();
    assert_eq!(a.shape(), &[4, 2]);

    assert_eq!(a.t(),
        array![[0., 1., 2., 3.],
               [4., 5., 6., 7.]]);
}

#[test]
fn append_array1()
{
    let mut a = Array::zeros((0, 4));
    a.append(Axis(0), aview2(&[[0., 1., 2., 3.]])).unwrap();
    println!("{:?}", a);
    a.append(Axis(0), aview2(&[[4., 5., 6., 7.]])).unwrap();
    println!("{:?}", a);
    //a.push_column(aview1(&[4., 5., 6., 7.])).unwrap();
    //assert_eq!(a.shape(), &[4, 2]);

    assert_eq!(a,
        array![[0., 1., 2., 3.],
               [4., 5., 6., 7.]]);

    a.append(Axis(0), aview2(&[[5., 5., 4., 4.], [3., 3., 2., 2.]]))
        .unwrap();
    println!("{:?}", a);
    assert_eq!(a,
        array![[0., 1., 2., 3.],
               [4., 5., 6., 7.],
               [5., 5., 4., 4.],
               [3., 3., 2., 2.]]);
}

#[test]
fn append_array_3d()
{
    let mut a = Array::zeros((0, 2, 2));
    a.append(Axis(0), array![[[0, 1], [2, 3]]].view()).unwrap();
    println!("{:?}", a);

    let aa = array![[[51, 52], [53, 54]], [[55, 56], [57, 58]]];
    let av = aa.view();
    println!("Send {:?} to append", av);
    a.append(Axis(0), av).unwrap();

    a.swap_axes(0, 1);
    let aa = array![[[71, 72], [73, 74]], [[75, 76], [77, 78]]];
    let mut av = aa.view();
    av.swap_axes(0, 1);
    println!("Send {:?} to append", av);
    a.append(Axis(1), av).unwrap();
    println!("{:?}", a);
    let aa = array![[[81, 82], [83, 84]], [[85, 86], [87, 88]]];
    let mut av = aa.view();
    av.swap_axes(0, 1);
    println!("Send {:?} to append", av);
    a.append(Axis(1), av).unwrap();
    println!("{:?}", a);
    assert_eq!(a,
        array![[[0, 1],
                [51, 52],
                [55, 56],
                [71, 72],
                [75, 76],
                [81, 82],
                [85, 86]],
               [[2, 3],
                [53, 54],
                [57, 58],
                [73, 74],
                [77, 78],
                [83, 84],
                [87, 88]]]);
}

#[test]
fn test_append_2d()
{
    // create an empty array and append
    let mut a = Array::zeros((0, 4));
    let ones = ArrayView::from(&[1.; 12])
        .into_shape_with_order((3, 4))
        .unwrap();
    let zeros = ArrayView::from(&[0.; 8])
        .into_shape_with_order((2, 4))
        .unwrap();
    a.append(Axis(0), ones).unwrap();
    a.append(Axis(0), zeros).unwrap();
    a.append(Axis(0), ones).unwrap();
    println!("{:?}", a);
    assert_eq!(a.shape(), &[8, 4]);
    for (i, row) in a.rows().into_iter().enumerate() {
        let ones = !(3..5).contains(&i);
        assert!(row.iter().all(|&x| x == ones as i32 as f64), "failed on lane {}", i);
    }

    let mut a = Array::zeros((0, 4));
    a = a.reversed_axes();
    let ones = ones.reversed_axes();
    let zeros = zeros.reversed_axes();
    a.append(Axis(1), ones).unwrap();
    a.append(Axis(1), zeros).unwrap();
    a.append(Axis(1), ones).unwrap();
    println!("{:?}", a);
    assert_eq!(a.shape(), &[4, 8]);

    for (i, row) in a.columns().into_iter().enumerate() {
        let ones = !(3..5).contains(&i);
        assert!(row.iter().all(|&x| x == ones as i32 as f64), "failed on lane {}", i);
    }
}

#[test]
fn test_append_middle_axis()
{
    // ensure we can append to Axis(1) by letting it become outermost
    let mut a = Array::<i32, _>::zeros((3, 0, 2));
    a.append(
        Axis(1),
        Array::from_iter(0..12)
            .into_shape_with_order((3, 2, 2))
            .unwrap()
            .view(),
    )
    .unwrap();
    println!("{:?}", a);
    a.append(
        Axis(1),
        Array::from_iter(12..24)
            .into_shape_with_order((3, 2, 2))
            .unwrap()
            .view(),
    )
    .unwrap();
    println!("{:?}", a);

    // ensure we can append to Axis(1) by letting it become outermost
    let mut a = Array::<i32, _>::zeros((3, 1, 2));
    a.append(
        Axis(1),
        Array::from_iter(0..12)
            .into_shape_with_order((3, 2, 2))
            .unwrap()
            .view(),
    )
    .unwrap();
    println!("{:?}", a);
    a.append(
        Axis(1),
        Array::from_iter(12..24)
            .into_shape_with_order((3, 2, 2))
            .unwrap()
            .view(),
    )
    .unwrap();
    println!("{:?}", a);
}

#[test]
fn test_append_zero_size()
{
    {
        let mut a = Array::<i32, _>::zeros((0, 0));
        a.append(Axis(0), aview2(&[[]])).unwrap();
        a.append(Axis(0), aview2(&[[]])).unwrap();
        assert_eq!(a.len(), 0);
        assert_eq!(a.shape(), &[2, 0]);
    }

    {
        let mut a = Array::<i32, _>::zeros((0, 0));
        a.append(Axis(1), ArrayView1::from(&[]).into_shape_with_order((0, 1)).unwrap())
            .unwrap();
        a.append(Axis(1), ArrayView1::from(&[]).into_shape_with_order((0, 1)).unwrap())
            .unwrap();
        assert_eq!(a.len(), 0);
        assert_eq!(a.shape(), &[0, 2]);
    }
}

#[test]
fn push_row_neg_stride_3()
{
    let mut a = Array::zeros((0, 4));
    a.push_row(aview1(&[0., 1., 2., 3.])).unwrap();
    a.invert_axis(Axis(1));
    a.push_row(aview1(&[4., 5., 6., 7.])).unwrap();
    assert_eq!(a.shape(), &[2, 4]);
    assert_eq!(a, array![[3., 2., 1., 0.], [4., 5., 6., 7.]]);
    assert_eq!(a.strides(), &[4, -1]);
}

#[test]
fn push_row_ignore_strides_length_one_axes()
{
    let strides = &[0, 1, 10, 20];
    for invert in &[vec![], vec![0], vec![1], vec![0, 1]] {
        for &stride0 in strides {
            for &stride1 in strides {
                let mut a = Array::from_shape_vec([1, 1].strides([stride0, stride1]), vec![0.]).unwrap();
                for &ax in invert {
                    a.invert_axis(Axis(ax));
                }
                a.push_row(aview1(&[1.])).unwrap();
                assert_eq!(a.shape(), &[2, 1]);
                assert_eq!(a, array![[0.], [1.]]);
                assert_eq!(a.stride_of(Axis(0)), 1);
            }
        }
    }
}

#[test]
#[should_panic(expected = "IncompatibleShape")]
fn zero_dimensional_error1()
{
    let mut a = Array::zeros(()).into_dyn();
    a.append(Axis(0), arr0(0).into_dyn().view()).unwrap();
}

#[test]
#[should_panic(expected = "IncompatibleShape")]
fn zero_dimensional_error2()
{
    let mut a = Array::zeros(()).into_dyn();
    a.push(Axis(0), arr0(0).into_dyn().view()).unwrap();
}

#[test]
fn zero_dimensional_ok()
{
    let mut a = Array::zeros(0);
    let one = aview0(&1);
    let two = aview0(&2);
    a.push(Axis(0), two).unwrap();
    a.push(Axis(0), one).unwrap();
    a.push(Axis(0), one).unwrap();
    assert_eq!(a, array![2, 1, 1]);
}

#[test]
fn append_empty_negative_stride_stays_in_bounds()
{
    // Regression test for issue #1638:
    // Appending an empty view along a growing axis of an empty array with a
    // negative stride must not leave the strides invalid for the new shape.
    let shape = (2, 0).strides((usize::MAX, 102));
    let buf = vec![0u8; 2];
    let base_addr = buf.as_ptr() as usize;
    let end_addr = base_addr + buf.len();
    let mut array = Array::from_shape_vec(shape, buf).unwrap();

    array
        .append(Axis(0), ArrayView2::from_shape((100, 0), &[]).unwrap())
        .unwrap();
    assert_eq!(array.shape(), &[102, 0]);

    let slice_mut = array.as_slice_memory_order_mut().unwrap();
    assert!(slice_mut.is_empty());
    let ptr_mut = slice_mut.as_ptr() as usize;
    assert!(ptr_mut >= base_addr && ptr_mut <= end_addr);

    let slice = array.as_slice_memory_order().unwrap();
    assert!(slice.is_empty());
    let ptr = slice.as_ptr() as usize;
    assert!(ptr >= base_addr && ptr <= end_addr);
    assert_eq!(array.strides(), &[0, 0]);

    let mut cloned = array.clone();
    assert_eq!(cloned.shape(), &[102, 0]);
    assert_eq!(cloned.strides(), &[0, 0]);
    cloned.invert_axis(Axis(0));
    assert_eq!(cloned.as_slice_memory_order_mut(), Some(&mut [][..]));

    array.invert_axis(Axis(0));
    let inv_ptr = array.as_ptr() as usize;
    assert!(inv_ptr >= base_addr && inv_ptr <= end_addr);
    assert_eq!(array.as_slice_memory_order_mut(), Some(&mut [][..]));

    let (raw_vec, offset) = array.into_raw_vec_and_offset();
    assert_eq!(raw_vec, vec![0u8; 2]);
    assert_eq!(offset, None);
}

#[test]
fn append_empty_positive_and_sliced_strides_stay_in_bounds()
{
    // Custom positive stride on empty array
    {
        let shape = (2, 0).strides((1, 102));
        let buf = vec![0u8; 2];
        let base_addr = buf.as_ptr() as usize;
        let end_addr = base_addr + buf.len();
        let mut array = Array::from_shape_vec(shape, buf).unwrap();

        array
            .append(Axis(0), ArrayView2::from_shape((100, 0), &[]).unwrap())
            .unwrap();
        assert_eq!(array.shape(), &[102, 0]);
        assert_eq!(array.strides(), &[0, 0]);

        array.invert_axis(Axis(0));
        let ptr = array.as_ptr() as usize;
        assert!(ptr >= base_addr && ptr <= end_addr);
        assert_eq!(array.as_slice_memory_order_mut(), Some(&mut [][..]));

        let sub = array.slice(s![100.., ..]);
        let sub_ptr = sub.as_ptr() as usize;
        assert!(sub_ptr >= base_addr && sub_ptr <= end_addr);
    }

    // Ordinary sliced array without custom strides (still has non-zero stride along Axis(0))
    {
        let mut array = Array2::<u8>::zeros((2, 5));
        let base_addr = array.as_ptr() as usize;
        let end_addr = base_addr + 10;
        array.slice_collapse(s![.., 0..0]);
        assert_eq!(array.shape(), &[2, 0]);
        assert_eq!(array.strides(), &[5, 0]);

        array
            .append(Axis(0), ArrayView2::from_shape((100, 0), &[]).unwrap())
            .unwrap();
        assert_eq!(array.shape(), &[102, 0]);
        assert_eq!(array.strides(), &[0, 0]);

        array.invert_axis(Axis(0));
        let ptr = array.as_ptr() as usize;
        assert!(ptr >= base_addr && ptr <= end_addr);
        assert_eq!(array.as_slice_memory_order_mut(), Some(&mut [][..]));
    }

    // Huge stride on length-1 axis of zero-capacity empty array
    {
        let shape = (1, 0).strides((isize::MAX as usize, 102));
        let mut array = Array::<u8, _>::from_shape_vec(shape, vec![]).unwrap();
        array
            .append(Axis(0), ArrayView2::from_shape((100, 0), &[]).unwrap())
            .unwrap();
        assert_eq!(array.shape(), &[101, 0]);
        assert_eq!(array.strides(), &[0, 0]);
        array.invert_axis(Axis(0));
        assert_eq!(array.as_slice_memory_order_mut(), Some(&mut [][..]));
    }

    // Via push / push_row on empty array with negative stride
    {
        let shape = (2, 0).strides((usize::MAX, 102));
        let buf = vec![0u8; 2];
        let base_addr = buf.as_ptr() as usize;
        let end_addr = base_addr + buf.len();
        let mut array = Array::from_shape_vec(shape, buf).unwrap();

        array.push_row(aview1(&[])).unwrap();
        assert_eq!(array.shape(), &[3, 0]);
        assert_eq!(array.strides(), &[0, 0]);
        array.invert_axis(Axis(0));
        let ptr = array.as_ptr() as usize;
        assert!(ptr >= base_addr && ptr <= end_addr);
        assert_eq!(array.as_slice_memory_order_mut(), Some(&mut [][..]));
    }
}

#[test]
fn append_empty_dim_overflow_errors()
{
    let mut array = Array2::<u8>::zeros((2, 0));
    let huge = ArrayView2::<u8>::from_shape((isize::MAX as usize, 0), &[]).unwrap();
    assert_eq!(
        array.append(Axis(0), huge),
        Err(ShapeError::from_kind(ErrorKind::Overflow))
    );
    assert_eq!(array.shape(), &[2, 0]);
}

#[test]
fn append_empty_drop_and_subsequent_nonempty_append()
{
    use std::cell::Cell;
    use std::rc::Rc;

    #[derive(Clone)]
    struct DropCounter(Rc<Cell<usize>>);
    impl Drop for DropCounter
    {
        fn drop(&mut self)
        {
            self.0.set(self.0.get() + 1);
        }
    }

    // Dropping the array directly after empty append
    {
        let drops = Rc::new(Cell::new(0));
        let shape = (2, 0).strides((usize::MAX, 102));
        let mut array =
            Array::from_shape_vec(shape, vec![DropCounter(drops.clone()), DropCounter(drops.clone())]).unwrap();
        let empty = ArrayView2::<DropCounter>::from_shape((100, 0), &[]).unwrap();
        array.append(Axis(0), empty).unwrap();
        assert_eq!(drops.get(), 0);
        drop(array);
        assert_eq!(drops.get(), 2);
    }

    // Consuming via into_iter (exercises drop_unreachable_raw)
    {
        let drops = Rc::new(Cell::new(0));
        let shape = (2, 0).strides((usize::MAX, 102));
        let mut array =
            Array::from_shape_vec(shape, vec![DropCounter(drops.clone()), DropCounter(drops.clone())]).unwrap();
        let empty = ArrayView2::<DropCounter>::from_shape((100, 0), &[]).unwrap();
        array.append(Axis(0), empty).unwrap();
        assert_eq!(array.into_iter().count(), 0);
        assert_eq!(drops.get(), 2);
    }

    // Subsequent non-empty append along the zero-length axis
    {
        let drops = Rc::new(Cell::new(0));
        let shape = (2, 0).strides((usize::MAX, 102));
        let mut array =
            Array::from_shape_vec(shape, vec![DropCounter(drops.clone()), DropCounter(drops.clone())]).unwrap();
        let empty = ArrayView2::<DropCounter>::from_shape((3, 0), &[]).unwrap();
        array.append(Axis(0), empty).unwrap();
        assert_eq!(array.shape(), &[5, 0]);

        let fill_item = DropCounter(drops.clone());
        let fill = Array2::from_elem((5, 2), fill_item);
        array.append(Axis(1), fill.view()).unwrap();
        assert_eq!(array.shape(), &[5, 2]);
        assert_eq!(array.len(), 10);
        // The 2 unreachable elements from the original backing buffer must have been dropped.
        assert_eq!(drops.get(), 2);
        drop(fill);
        drop(array);
        assert_eq!(drops.get(), 2 + 10 + 10);
    }
}

#[test]
fn append_zero_increment_preserves_nonempty_array()
{
    let mut a = array![[1, 2, 3], [4, 5, 6]];
    a.invert_axis(Axis(0));
    let strides_before = a.strides().to_vec();
    let empty = ArrayView2::<i32>::from_shape((0, 3), &[]).unwrap();
    a.append(Axis(0), empty).unwrap();
    assert_eq!(a, array![[4, 5, 6], [1, 2, 3]]);
    assert_eq!(a.strides(), strides_before.as_slice());
}
