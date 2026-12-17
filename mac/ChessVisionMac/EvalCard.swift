import Charts
import SwiftUI

/// Who's ahead after each move you pinched, from White's side (+ = White better).
/// Green dot: you played the suggested move. Yellow: you played your own.
struct EvalCard: View {
    @EnvironmentObject private var model: Model

    var body: some View {
        let points = model.info?.game.evals ?? []
        Card(title: "Evaluation", trailing: headline(points.last), trailingColor: Theme.yellow, fillsHeight: true) {
            if points.count < 2 {
                Text(points.isEmpty ? "The graph starts with your first pinch in a game."
                                    : "Pinch again after the next moves to draw the graph.")
                    .font(.system(size: 12)).foregroundStyle(Theme.secondary)
                    .frame(maxWidth: .infinity, minHeight: 60, alignment: .leading)
            } else {
                chart(points)
                VStack(alignment: .leading, spacing: 4) {
                    legend(Theme.green, "You played the suggestion")
                    legend(Theme.yellow, "You played your own move")
                }
                .font(.system(size: 11)).foregroundStyle(Theme.secondary)
            }
        }
    }

    private func chart(_ points: [EvalPoint]) -> some View {
        let limit = max(2, min(10, (points.map { abs($0.eval) }.max() ?? 1).rounded(.up)))
        return Chart {
            RuleMark(y: .value("Even", 0)).foregroundStyle(Color(hex: 0x3A3D42))
                .lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 4]))
            ForEach(points) { p in
                AreaMark(x: .value("Move", p.ply), yStart: .value("Even", 0), yEnd: .value("Eval", p.eval))
                    .foregroundStyle(Theme.yellow.opacity(0.12))
                LineMark(x: .value("Move", p.ply), y: .value("Eval", p.eval))
                    .foregroundStyle(Theme.yellow).lineStyle(StrokeStyle(lineWidth: 2.5))
                if let followed = p.followed {
                    PointMark(x: .value("Move", p.ply), y: .value("Eval", p.eval))
                        .foregroundStyle(followed ? Theme.green : Theme.yellow).symbolSize(60)
                        .accessibilityLabel("After \(p.after)")
                        .accessibilityValue(String(format: "%+.1f, %@", p.eval, followed ? "suggestion played" : "own move"))
                }
            }
        }
        .chartYScale(domain: -limit...limit)
        .chartXAxis {
            // At most 4 move labels, so they fit the narrow card.
            AxisMarks(values: stride(from: 0, to: points.count, by: max(1, (points.count + 3) / 4)).map { points[$0].ply }) { v in
                AxisValueLabel {
                    if let ply = v.as(Int.self), let p = points.first(where: { $0.ply == ply }) {
                        Text(p.after).font(.system(size: 10)).foregroundStyle(Theme.faint)
                    }
                }
            }
        }
        .chartYAxis {
            AxisMarks(position: .leading, values: [-limit, 0, limit]) { v in
                AxisGridLine().foregroundStyle(Theme.divider)
                AxisValueLabel {
                    if let y = v.as(Double.self) { Text(y == 0 ? "0" : String(format: "%+.0f", y)).foregroundStyle(Theme.faint) }
                }
            }
        }
        .frame(height: 150)
    }

    private func headline(_ p: EvalPoint?) -> String? {
        guard let p else { return nil }
        if abs(p.eval) < 0.15 { return "Even" }
        return String(format: "%+.1f for %@", abs(p.eval), p.eval > 0 ? "White" : "Black")
    }

    private func legend(_ color: Color, _ text: String) -> some View {
        HStack(spacing: 5) { Circle().fill(color).frame(width: 8, height: 8); Text(text) }
    }
}
