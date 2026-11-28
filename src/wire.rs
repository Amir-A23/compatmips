//! A bounds-checked little-endian reader over untrusted bytes. Every read
//! either returns borrowed data with the input's lifetime or `BadLength`; it
//! never indexes out of range or panics.

use crate::Error;

pub(crate) struct Cursor<'a> {
    rest: &'a [u8],
}

impl<'a> Cursor<'a> {
    pub(crate) const fn new(buf: &'a [u8]) -> Self {
        Self { rest: buf }
    }

    pub(crate) fn take<const N: usize>(&mut self) -> Result<&'a [u8; N], Error> {
        let (head, tail) = self.rest.split_first_chunk::<N>().ok_or(Error::BadLength)?;
        self.rest = tail;
        Ok(head)
    }

    pub(crate) fn take_slice(&mut self, len: usize) -> Result<&'a [u8], Error> {
        let (head, tail) = self.rest.split_at_checked(len).ok_or(Error::BadLength)?;
        self.rest = tail;
        Ok(head)
    }

    pub(crate) fn u8(&mut self) -> Result<u8, Error> {
        let [b] = *self.take::<1>()?;
        Ok(b)
    }

    pub(crate) fn u16(&mut self) -> Result<u16, Error> {
        Ok(u16::from_le_bytes(*self.take::<2>()?))
    }

    pub(crate) fn u32(&mut self) -> Result<u32, Error> {
        Ok(u32::from_le_bytes(*self.take::<4>()?))
    }

    pub(crate) fn i32(&mut self) -> Result<i32, Error> {
        Ok(i32::from_le_bytes(*self.take::<4>()?))
    }

    pub(crate) fn u64(&mut self) -> Result<u64, Error> {
        Ok(u64::from_le_bytes(*self.take::<8>()?))
    }

    /// Succeeds only if every byte was consumed (no trailing garbage).
    pub(crate) const fn finish(self) -> Result<(), Error> {
        if self.rest.is_empty() {
            Ok(())
        } else {
            Err(Error::BadLength)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Cursor;
    use crate::Error;

    #[test]
    fn reads_little_endian_and_refuses_overruns() {
        let bytes = [1u8, 2, 3, 4, 0xFF, 0xFF, 9];
        let mut c = Cursor::new(&bytes);
        assert_eq!(c.u16(), Ok(0x0201));
        assert_eq!(c.u16(), Ok(0x0403));
        assert_eq!(c.take::<2>(), Ok(&[0xFF, 0xFF]));
        assert_eq!(c.u32(), Err(Error::BadLength));
        assert_eq!(c.u8(), Ok(9));
        assert_eq!(c.u8(), Err(Error::BadLength));
        assert_eq!(c.finish(), Ok(()));
    }

    #[test]
    fn finish_rejects_trailing_bytes() {
        let bytes = [0u8; 3];
        let mut c = Cursor::new(&bytes);
        assert!(c.take::<2>().is_ok());
        assert_eq!(c.finish(), Err(Error::BadLength));
    }

    #[test]
    fn take_slice_is_checked() {
        let bytes = [0u8; 4];
        let mut c = Cursor::new(&bytes);
        assert_eq!(c.take_slice(5), Err(Error::BadLength));
        assert_eq!(c.take_slice(4).map(<[u8]>::len), Ok(4));
    }
}
