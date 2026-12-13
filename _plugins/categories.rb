module Jekyll
  class CategoryPages < Generator
    def generate(site)
      site.posts.docs.group_by { |post| post.data["category"] }.each do |name, posts|
        next if name.to_s.empty?

        slug = Utils.slugify(name)
        page = PageWithoutAFile.new(site, site.source, "category/#{slug}", "index.html")
        page.data.merge!("layout" => "category", "title" => name, "posts" => posts.reverse)
        site.pages << page
      end
    end
  end
end
