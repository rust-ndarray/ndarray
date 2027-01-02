use std::marker::PhantomData;

use super::assert_valid_dim_strides;
use super::concat_axes;
use crate::imp_prelude::*;
use crate::Baseiter;
use crate::DimAdd;
use crate::IntoDimension;
use crate::{Layout, NdProducer};

impl_ndproducer! {
    ['a, A, D: Dimension]
    [Clone => 'a, A, D: Clone ]
    ExactChunks {
        base,
        life,
        chunk,
        inner_strides,
    }
    ExactChunks<'a, A, D> {
        type Item = ArrayView<'a, A, D>;
        type Dim = D;

        unsafe fn item(&self, ptr) {
            ArrayView::new_(ptr, self.chunk.clone(),
                            self.inner_strides.clone())
        }
    }
}

/// Exact chunks producer and iterable.
///
/// See [`.exact_chunks()`](crate::ArrayRef::exact_chunks) for more
/// information.
//#[derive(Debug)]
pub struct ExactChunks<'a, A, D>
{
    base: RawArrayView<A, D>,
    life: PhantomData<&'a A>,
    chunk: D,
    inner_strides: D,
}

impl<'a, A, D: Dimension> ExactChunks<'a, A, D>
{
    /// Creates a new exact chunks producer.
    ///
    /// **Panics** if any chunk dimension is zero
    pub(crate) fn new<E>(a: ArrayView<'a, A, D>, chunk: E) -> Self
    where E: IntoDimension<Dim = D>
    {
        let mut a = a.into_raw_view();
        let chunk = chunk.into_dimension();
        ndassert!(
            a.ndim() == chunk.ndim(),
            concat!(
                "Chunk dimension {} does not match array dimension {} ",
                "(with array of shape {:?})"
            ),
            chunk.ndim(),
            a.ndim(),
            a.shape()
        );
        for i in 0..a.ndim() {
            a.parts.dim[i] /= chunk[i];
        }
        let inner_strides = a.parts.strides.clone();
        a.parts.strides *= &chunk;

        ExactChunks {
            base: a,
            life: PhantomData,
            chunk,
            inner_strides,
        }
    }

    /// Returns a view such that the outer axes are the iteration axes and the
    /// inner axes are the axes of the chunks.
    ///
    /// The outer axes have the shape of the chunk iterator and the inner axes
    /// have the shape of the chunks.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::{array, s};
    ///
    /// let arr = array![
    ///     [0, 1, 2, 3],
    ///     [4, 5, 6, 7],
    ///     [8, 9, 10, 11],
    ///     [12, 13, 14, 15],
    /// ];
    /// let chunks = arr.exact_chunks((2, 2)).into_view();
    /// assert_eq!(chunks.shape(), &[2, 2, 2, 2]);
    /// assert_eq!(chunks.slice(s![0, 0, .., ..]), arr.slice(s![0..2, 0..2]));
    /// assert_eq!(chunks.slice(s![0, 1, .., ..]), arr.slice(s![0..2, 2..4]));
    /// assert_eq!(chunks.slice(s![1, 0, .., ..]), arr.slice(s![2..4, 0..2]));
    /// assert_eq!(chunks.slice(s![1, 1, .., ..]), arr.slice(s![2..4, 2..4]));
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if the resulting view shape or stride offset overflows
    /// `isize::MAX`.
    pub fn into_view(self) -> ArrayView<'a, A, <D as DimAdd<D>>::Output>
    {
        let (dim, strides) =
            concat_axes(&self.base.parts.dim, &self.chunk, &self.base.parts.strides, &self.inner_strides);
        assert_valid_dim_strides::<A, _>(&dim, &strides);
        unsafe { ArrayView::new(self.base.parts.ptr, dim, strides) }
    }
}

impl<'a, A, D> IntoIterator for ExactChunks<'a, A, D>
where
    D: Dimension,
    A: 'a,
{
    type Item = <Self::IntoIter as Iterator>::Item;
    type IntoIter = ExactChunksIter<'a, A, D>;
    fn into_iter(self) -> Self::IntoIter
    {
        ExactChunksIter {
            iter: self.base.into_base_iter(),
            life: self.life,
            chunk: self.chunk,
            inner_strides: self.inner_strides,
        }
    }
}

/// Exact chunks iterator.
///
/// See [`.exact_chunks()`](crate::ArrayRef::exact_chunks) for more
/// information.
pub struct ExactChunksIter<'a, A, D>
{
    iter: Baseiter<A, D>,
    life: PhantomData<&'a A>,
    chunk: D,
    inner_strides: D,
}

impl_ndproducer! {
    ['a, A, D: Dimension]
    [Clone => ]
    ExactChunksMut {
        base,
        life,
        chunk,
        inner_strides,
    }
    ExactChunksMut<'a, A, D> {
        type Item = ArrayViewMut<'a, A, D>;
        type Dim = D;

        unsafe fn item(&self, ptr) {
            ArrayViewMut::new_(ptr,
                               self.chunk.clone(),
                               self.inner_strides.clone())
        }
    }
}

/// Exact chunks producer and iterable.
///
/// See [`.exact_chunks_mut()`](crate::ArrayRef::exact_chunks_mut)
/// for more information.
//#[derive(Debug)]
pub struct ExactChunksMut<'a, A, D>
{
    base: RawArrayViewMut<A, D>,
    life: PhantomData<&'a mut A>,
    chunk: D,
    inner_strides: D,
}

impl<'a, A, D: Dimension> ExactChunksMut<'a, A, D>
{
    /// Creates a new exact chunks producer.
    ///
    /// **Panics** if any chunk dimension is zero
    pub(crate) fn new<E>(a: ArrayViewMut<'a, A, D>, chunk: E) -> Self
    where E: IntoDimension<Dim = D>
    {
        let mut a = a.into_raw_view_mut();
        let chunk = chunk.into_dimension();
        ndassert!(
            a.ndim() == chunk.ndim(),
            concat!(
                "Chunk dimension {} does not match array dimension {} ",
                "(with array of shape {:?})"
            ),
            chunk.ndim(),
            a.ndim(),
            a.shape()
        );
        for i in 0..a.ndim() {
            a.parts.dim[i] /= chunk[i];
        }
        let inner_strides = a.parts.strides.clone();
        a.parts.strides *= &chunk;

        ExactChunksMut {
            base: a,
            life: PhantomData,
            chunk,
            inner_strides,
        }
    }

    /// Returns a mutable view such that the outer axes are the iteration axes
    /// and the inner axes are the axes of the chunks.
    ///
    /// The outer axes have the shape of the chunk iterator and the inner axes
    /// have the shape of the chunks.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::{array, s};
    ///
    /// let mut arr = array![
    ///     [0, 0, 0, 0],
    ///     [0, 0, 0, 0],
    ///     [0, 0, 0, 0],
    ///     [0, 0, 0, 0],
    /// ];
    /// let mut chunks = arr.exact_chunks_mut((2, 2)).into_view_mut();
    /// assert_eq!(chunks.shape(), &[2, 2, 2, 2]);
    /// chunks.slice_mut(s![0, 0, .., ..]).fill(1);
    /// chunks.slice_mut(s![1, 1, .., ..]).fill(2);
    /// drop(chunks);
    /// assert_eq!(
    ///     arr,
    ///     array![
    ///         [1, 1, 0, 0],
    ///         [1, 1, 0, 0],
    ///         [0, 0, 2, 2],
    ///         [0, 0, 2, 2],
    ///     ]
    /// );
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if the resulting view shape or stride offset overflows
    /// `isize::MAX`.
    pub fn into_view_mut(self) -> ArrayViewMut<'a, A, <D as DimAdd<D>>::Output>
    {
        let (dim, strides) =
            concat_axes(&self.base.parts.dim, &self.chunk, &self.base.parts.strides, &self.inner_strides);
        assert_valid_dim_strides::<A, _>(&dim, &strides);
        unsafe { ArrayViewMut::new(self.base.parts.ptr, dim, strides) }
    }
}

impl<'a, A, D> IntoIterator for ExactChunksMut<'a, A, D>
where
    D: Dimension,
    A: 'a,
{
    type Item = <Self::IntoIter as Iterator>::Item;
    type IntoIter = ExactChunksIterMut<'a, A, D>;
    fn into_iter(self) -> Self::IntoIter
    {
        ExactChunksIterMut {
            iter: self.base.into_base_iter(),
            life: self.life,
            chunk: self.chunk,
            inner_strides: self.inner_strides,
        }
    }
}

impl_iterator! {
    ['a, A, D: Dimension]
    [Clone => 'a, A, D: Clone]
    ExactChunksIter {
        iter,
        life,
        chunk,
        inner_strides,
    }
    ExactChunksIter<'a, A, D> {
        type Item = ArrayView<'a, A, D>;

        fn item(&mut self, ptr) {
            unsafe {
                ArrayView::new(
                    ptr,
                    self.chunk.clone(),
                    self.inner_strides.clone())
            }
        }
    }
}

impl_iterator! {
    ['a, A, D: Dimension]
    [Clone => ]
    ExactChunksIterMut {
        iter,
        chunk,
        inner_strides,
    }
    ExactChunksIterMut<'a, A, D> {
        type Item = ArrayViewMut<'a, A, D>;

        fn item(&mut self, ptr) {
            unsafe {
                ArrayViewMut::new(
                    ptr,
                    self.chunk.clone(),
                    self.inner_strides.clone())
            }
        }
    }
}

/// Exact chunks iterator.
///
/// See [`.exact_chunks_mut()`](crate::ArrayRef::exact_chunks_mut)
/// for more information.
pub struct ExactChunksIterMut<'a, A, D>
{
    iter: Baseiter<A, D>,
    life: PhantomData<&'a mut A>,
    chunk: D,
    inner_strides: D,
}

send_sync_read_only!(ExactChunks);
send_sync_read_only!(ExactChunksIter);

send_sync_read_write!(ExactChunksMut);
send_sync_read_write!(ExactChunksIterMut);
