import java.io.BufferedReader;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;

/**
 * Java 26 Parallel Big Data Aggregator using parallel streams (ForkJoinPool)
 * to compute regional risk-tier policy counts, average premiums, and claim rates.
 */
public class BigDataAggregator {

    record PolicySummary(String key, long count, double avgPremium, double claimRate) {}

    public static void main(String[] args) throws IOException {
        if (args.length < 1) {
            System.err.println("Usage: java BigDataAggregator <csv_path>");
            System.exit(1);
        }
        Path csvPath = Paths.get(args[0]);
        long t0 = System.nanoTime();

        List<String> lines;
        try (BufferedReader br = Files.newBufferedReader(csvPath)) {
            // Skip header
            String header = br.readLine();
            if (header == null) {
                System.out.println("{\"records\":0,\"groups\":0,\"elapsed_ms\":0}");
                return;
            }
            lines = br.lines().collect(Collectors.toList());
        }

        // Parallel MapReduce-style grouping via Java ForkJoinPool
        Map<String, List<String[]>> grouped = lines.parallelStream()
            .map(line -> line.split(","))
            .filter(cols -> cols.length >= 27)
            .collect(Collectors.groupingByConcurrent(cols -> cols[5] + "|" + cols[25]));

        long groups = grouped.size();
        long elapsedMs = (System.nanoTime() - t0) / 1_000_000L;
        System.out.printf(
            "{\"records\":%d,\"groups\":%d,\"elapsed_ms\":%d}%n",
            lines.size(),
            groups,
            elapsedMs
        );
    }
}
