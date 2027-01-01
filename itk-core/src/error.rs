use std::fmt;

/// The result type shared by the ITK for Rust crates.
pub type Result<T> = std::result::Result<T, Error>;

/// An error from an ITK for Rust operation.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// A size, spacing, direction, index, or parameter is not usable.
    Invalid(String),
    /// A file or data type is valid, but this implementation does not handle it.
    Unsupported(String),
    /// A file does not follow its format.
    Format(String),
    /// An operating system input or output error.
    Io(std::io::Error),
}

impl Error {
    /// An [`Error::Invalid`] with a message.
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::Invalid(message.into())
    }

    /// An [`Error::Unsupported`] with a message.
    pub fn unsupported(message: impl Into<String>) -> Self {
        Self::Unsupported(message.into())
    }

    /// An [`Error::Format`] with a message.
    pub fn format(message: impl Into<String>) -> Self {
        Self::Format(message.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(m) => write!(f, "invalid input: {m}"),
            Self::Unsupported(m) => write!(f, "unsupported: {m}"),
            Self::Format(m) => write!(f, "malformed data: {m}"),
            Self::Io(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}
