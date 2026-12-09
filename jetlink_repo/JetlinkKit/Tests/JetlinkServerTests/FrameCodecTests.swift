import Foundation
import Testing
import libzstd

@testable import JetlinkServer

/// FrameDecoder against jetlink/codec.py's encoding, made here the same way:
/// each row's differences, zstd level 1 a chunk, then the count and sizes.
@Suite("Frame codec")
struct FrameCodecTests {
  /// A big model's image, 2 x 6 x 128 x 256.
  static let row = 256
  static let count = 2 * 6 * 128 * 256

  static func encode(_ image: [UInt8], row: Int = row, chunks: Int = 2) -> [UInt8] {
    var delta = image
    for start in stride(from: 0, to: image.count, by: row) {
      for i in (start + 1)..<(start + row) {
        delta[i] = image[i] &- image[i - 1]
      }
    }
    let each = image.count / chunks
    var frames: [[UInt8]] = []
    for c in 0..<chunks {
      var out = [UInt8](repeating: 0, count: ZSTD_compressBound(each))
      let size = delta.withUnsafeBytes { src in
        out.withUnsafeMutableBytes { dst in
          ZSTD_compress(dst.baseAddress, dst.count, src.baseAddress! + c * each, each, 1)
        }
      }
      #expect(ZSTD_isError(size) == 0)
      frames.append(Array(out[..<size]))
    }
    var encoded: [UInt8] = []
    func u32(_ v: Int) { withUnsafeBytes(of: UInt32(v).littleEndian) { encoded.append(contentsOf: $0) } }
    u32(chunks)
    frames.forEach { u32($0.count) }
    frames.forEach { encoded.append(contentsOf: $0) }
    return encoded
  }

  static func decode(_ encoded: [UInt8], decoder: FrameDecoder = FrameDecoder(), count: Int = count, row: Int = row) throws -> [UInt8] {
    var out = [UInt8](repeating: 0xAA, count: count)
    try encoded.withUnsafeBytes { src in
      try out.withUnsafeMutableBytes { dst in
        try decoder.decode(src, into: dst.baseAddress!, count: count, row: row)
      }
    }
    return out
  }

  /// A road's worth of picture: smooth along the row, with noise.
  static func picture(seed: UInt64) -> [UInt8] {
    var rng = SystemRandomNumberGenerator.Seeded(seed)
    return (0..<count).map { i in UInt8(truncatingIfNeeded: (i % row) * 200 / row + Int(rng.next() % 5)) }
  }

  @Test("Any bytes come back exactly, chunk counts other than 2 too")
  func roundTrip() throws {
    let decoder = FrameDecoder()
    var rng = SystemRandomNumberGenerator.Seeded(7)
    let noise = (0..<Self.count).map { _ in UInt8(truncatingIfNeeded: rng.next()) }
    for image in [Self.picture(seed: 1), noise, [UInt8](repeating: 0, count: Self.count), [UInt8](repeating: 255, count: Self.count)] {
      for chunks in [1, 2, 4] {
        #expect(try Self.decode(Self.encode(image, chunks: chunks), decoder: decoder) == image)
      }
    }
  }

  @Test("A real picture shrinks")
  func shrinks() {
    #expect(Self.encode(Self.picture(seed: 2)).count < Self.count / 2)
  }

  @Test("Broken encodings are errors, never a partial image taken for a whole one")
  func broken() {
    let good = Self.encode(Self.picture(seed: 3))
    func size(_ i: Int) -> Int { good[(4 + 4 * i)..<(8 + 4 * i)].reversed().reduce(0) { $0 << 8 | Int($1) } }
    func le(_ v: Int) -> [UInt8] { withUnsafeBytes(of: UInt32(v).littleEndian) { Array($0) } }
    let cases: [[UInt8]] = [
      [],
      [2, 0, 0],
      Array(good.dropLast()),
      good + [0],
      [0, 0, 0, 0],
      [3, 0, 0, 0] + good.dropFirst(4),
      // the same bytes in all, split a byte off from where the chunks meet
      Array(good[0..<4]) + le(size(0) - 1) + le(size(1) + 1) + good.dropFirst(12),
    ]
    for bad in cases {
      #expect(throws: (any Error).self) { try Self.decode(bad) }
    }
    // rows that do not split into the chunks
    #expect(throws: FrameDecoder.DecodeError.self) { try Self.decode(good, count: Self.count, row: 7) }
  }

  /// Decode time is for a release build on the device, which the log reports
  /// (CodecStats); a debug build here runs zstd unoptimized. Printed, not held.
  @Test("A big model's frame decodes, and how long it took is printed")
  func timed() throws {
    let encoded = Self.encode(Self.picture(seed: 4))
    let decoder = FrameDecoder()
    _ = try Self.decode(encoded, decoder: decoder)
    let started = Date()
    for _ in 0..<20 { _ = try Self.decode(encoded, decoder: decoder) }
    print("FrameDecoder: \(Date().timeIntervalSince(started) / 20 * 1000) ms a frame")
  }

  @Test("The log line comes every CodecStats.every frames, and counts over")
  func stats() {
    var stats = CodecStats()
    for _ in 1..<CodecStats.every {
      #expect(stats.add(encoded: 150 * 1024, plain: 393_216, ns: 1_000_000) == nil)
    }
    let line = stats.add(encoded: 150 * 1024, plain: 393_216, ns: 1_000_000)
    #expect(line == "400 compressed frames: 150 KB on average, 2.56x, decoded in 1.0 ms")
    #expect(stats.frames == 0)
  }
}

extension SystemRandomNumberGenerator {
  /// splitmix64: the same bytes every run.
  struct Seeded: RandomNumberGenerator {
    var state: UInt64
    init(_ seed: UInt64) { state = seed }
    mutating func next() -> UInt64 {
      state &+= 0x9E37_79B9_7F4A_7C15
      var z = state
      z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE5_E9B9
      z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
      return z ^ (z >> 31)
    }
  }
}
